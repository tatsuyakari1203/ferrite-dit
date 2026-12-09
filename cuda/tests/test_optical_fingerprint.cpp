/* test_optical_fingerprint.cpp -- Wave FD-W16b verification harness.
 *
 * Covers: POD layout/defaults, error codes (-1/-2), overlap checks, FP64 CPU
 * reference parity (result fields < 1e-3, signed CoC map < 1e-5), thin-lens
 * ground-truth recovery (< 5% on d_focus / k_blur), CUDA-Graph capture &
 * replay bit-exactness, 26 MP latency (< 15 ms) and a 3-cycle 0 B VRAM leak
 * check with cudaMemGetInfo delta == 0 after one warm-up cycle.
 */
#include "fdit_optical_fingerprint.h"

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>
#include <vector>
#include <algorithm>
#include <chrono>
#include <limits>
#include <cmath>

#define FP_CELLS_X 64
#define FP_CELLS_Y 48
#define FP_N_CELLS (FP_CELLS_X * FP_CELLS_Y)
#define FP_R1 4
#define FP_R2 9
#define FP_K1 (2 * FP_R1 + 1)
#define FP_K2 (2 * FP_R2 + 1)
#define FP_G1REG 18
#define FP_PI_D 3.14159265358979323846

static int g_failures = 0;
#define CHECK(cond) do { if (!(cond)) { \
    printf("FAIL %s:%d : %s\n", __FILE__, __LINE__, #cond); ++g_failures; } } while (0)
#define CHECK_MSG(cond, msg) do { if (!(cond)) { \
    printf("FAIL %s:%d : %s\n", __FILE__, __LINE__, msg); ++g_failures; } } while (0)

static void cuda_check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { printf("CUDA err %s: %s\n", what, cudaGetErrorString(e)); ++g_failures; }
}

/* ------------------------------------------------------------------ */
/* CPU reference mirror of the CUDA pipeline                           */
/* ------------------------------------------------------------------ */
struct CfgMirror {
    float sigma_small, sigma_large, grad_thresh;
    float min_depth_m, max_depth_m, max_coc_px, sigma_to_coc_scale, huber_delta;
    int min_inliers, input_is_linear;
};

static void build_kernels(float s, int r, float* G, float* D) {
    double ss = (double)s * (double)s;
    /* Normalize the smoothing kernel so sum(G) == 1.0 exactly (mirrors device). */
    double sum_g = 0.0;
    for (int kk = -r; kk <= r; ++kk) sum_g += exp(-((double)kk*(double)kk)/(2.0*ss));
    double gnorm = (sum_g > 0.0) ? 1.0 / sum_g : 0.0;
    for (int kk = -r; kk <= r; ++kk) {
        int i = kk + r;
        double graw = exp(-((double)kk*(double)kk)/(2.0*ss));
        /* Exact analytical derivative kernel D[k] = (-k/(s*s)) * G[k]. */
        double gk = graw * gnorm;
        double dk = -((double)kk)/ss*gk;
        G[i] = (float)gk; D[i] = (float)dk;
    }
}

static float srgb_to_linear(float c){ if(c<=0.04045f) return c/12.92f; return powf((c+0.055f)/1.055f,2.4f); }

static void load_rgb_lin(const std::vector<float>& rgb,int x,int y,int W,int H,int linear,float&r,float&g,float&b){
    if(x<0||y<0||x>=W||y>=H){r=g=b=0.f;return;}
    const float*p=&rgb[((size_t)y*W+x)*3];
    r=isfinite(p[0])?p[0]:0.f; g=isfinite(p[1])?p[1]:0.f; b=isfinite(p[2])?p[2]:0.f;
    if(!linear){r=srgb_to_linear(r);g=srgb_to_linear(g);b=srgb_to_linear(b);}
}
static float luma_at(const std::vector<float>& rgb,int x,int y,int W,int H,int linear){
    /* OOB coords are CLAMPED (never zero-padded), mirroring the device helper. */
    if(x<0)x=0;
    if(y<0)y=0;
    if(x>=W)x=W-1;
    if(y>=H)y=H-1;
    float r,g,b; load_rgb_lin(rgb,x,y,W,H,linear,r,g,b); return 0.2126f*r+0.7152f*g+0.0722f*b;
}
static float sample_ch(const std::vector<float>& rgb,float fx,float fy,int W,int H,int linear,int ch){
    if(fx<0.f)fx=0.f;
    if(fy<0.f)fy=0.f;
    if(fx>(float)(W-1))fx=(float)(W-1);
    if(fy>(float)(H-1))fy=(float)(H-1);
    int x0=(int)floorf(fx),y0=(int)floorf(fy),x1=x0+1,y1=y0+1; float tx=fx-(float)x0,ty=fy-(float)y0;
    if(x1>=W)x1=W-1;
    if(y1>=H)y1=H-1;
    if(x0<0)x0=0;
    if(y0<0)y0=0;
    const int dxs[4]={0,1,0,1},dys[4]={0,0,1,1}; const float wts[4]={(1.f-tx)*(1.f-ty),tx*(1.f-ty),(1.f-tx)*ty,tx*ty};
    float acc=0.f; for(int i=0;i<4;++i){float r,g,b;load_rgb_lin(rgb,x0+dxs[i],y0+dys[i],W,H,linear,r,g,b);float v=(ch==0)?r:((ch==1)?g:b);acc+=wts[i]*v;} return acc;
}

struct SampleM { float coc,r2,d,nx2,crt,dt; int valid; int ca_ok; };

struct MirrorOut { uint64_t cell_best[FP_N_CELLS]; SampleM samples[FP_N_CELLS]; };

static void mirror_scan(const std::vector<float>& rgb,const std::vector<float>& dep,int W,int H,const CfgMirror& c,
                        const float*G1,const float*D1,MirrorOut& out){
    for(int i=0;i<FP_N_CELLS;++i){out.cell_best[i]=0;out.samples[i].valid=0;out.samples[i].ca_ok=0;}
    /* g1 per pixel: true 2D separable Gaussian derivative (identical op order
     * to the tiled device kernel: derivative along one axis, G-smoothing other). */
    std::vector<float> g1((size_t)W*H), gxv((size_t)W*H), gyv((size_t)W*H);
    for(int y=0;y<H;++y)for(int x=0;x<W;++x){
        float gx=0,gy=0;
        for(int kk=0;kk<FP_K1;++kk){float sx_=0,sy_=0;
            for(int mm=0;mm<FP_K1;++mm){sx_+=G1[mm]*luma_at(rgb,x+kk-FP_R1,y+mm-FP_R1,W,H,c.input_is_linear);sy_+=G1[mm]*luma_at(rgb,x+mm-FP_R1,y+kk-FP_R1,W,H,c.input_is_linear);}
            gx+=D1[kk]*sx_;gy+=D1[kk]*sy_;}
        size_t id=(size_t)y*W+x; gxv[id]=gx;gyv[id]=gy;g1[id]=hypotf(gx,gy);
    }
    for(int y=0;y<H;++y)for(int x=0;x<W;++x){
        /* Skip the R2=9 border margin exactly like the device kernel. */
        if(x<FP_R2||y<FP_R2||x>=W-FP_R2||y>=H-FP_R2)continue;
        size_t id=(size_t)y*W+x; float g=g1[id];
        if(!(g>=c.grad_thresh))continue;
        /* finite RGB gate */
        {const float*p=&rgb[id*3];if(!(isfinite(p[0])&&isfinite(p[1])&&isfinite(p[2])))continue;}
        float zc=dep[id]; if(!isfinite(zc))continue; if(zc<c.min_depth_m||zc>c.max_depth_m)continue;
        float dc=1.0f/fmaxf(zc,c.min_depth_m); bool cont=true;
        const int nbx[4]={1,-1,0,0},nby[4]={0,0,1,-1};
        for(int n=0;n<4;++n){int nx_=x+nbx[n],ny_=y+nby[n];if(nx_<0||ny_<0||nx_>=W||ny_>=H)continue;float zn=dep[(size_t)ny_*W+nx_];if(!isfinite(zn)){cont=false;break;}float dn=1.0f/fmaxf(zn,c.min_depth_m);if(fabsf(dn-dc)>0.04f*fmaxf(dc,0.05f)){cont=false;break;}}
        if(!cont)continue;
        /* NMS with tile-region rule */
        int bx=(x/16)*16,by=(y/16)*16; int px=(x-bx)+1,py=(y-by)+1;
        float ox=llroundf(gxv[id]/g),oy=llroundf(gyv[id]/g);
        auto inreg=[&](int ax,int ay){return ax>=0&&ax<FP_G1REG&&ay>=0&&ay<FP_G1REG;};
        auto greg=[&](int ax,int ay)->float{int qx=bx-1+ax,qy=by-1+ay;if(qx<0||qy<0||qx>=W||qy>=H)return 0.f;return g1[(size_t)qy*W+qx];};
        int ax=px+(int)ox,ay=py+(int)oy,sx=px-(int)ox,sy=py-(int)oy;
        if(inreg(ax,ay)&&!(g>=greg(ax,ay)))continue;
        if(inreg(sx,sy)&&!(g>=greg(sx,sy)))continue;
        int cx_i=x*FP_CELLS_X/W,cy_i=y*FP_CELLS_Y/H;
        uint32_t gbits; memcpy(&gbits,&g,4);
        uint64_t pk=((uint64_t)gbits<<32)|(uint64_t)(uint32_t)((size_t)y*W+x);
        uint64_t&slot=out.cell_best[cy_i*FP_CELLS_X+cx_i]; if(pk>slot)slot=pk;
    }
}

static void mirror_measure(const std::vector<float>& rgb,const std::vector<float>& dep,int W,int H,const CfgMirror& c,
                           const float*G1,const float*D1,const float*G2,const float*D2,MirrorOut& out){
    for(int cell=0;cell<FP_N_CELLS;++cell){ if(out.cell_best[cell]==0)continue;
        uint32_t idx=(uint32_t)(out.cell_best[cell]&0xffffffffull); int x=(int)(idx%(uint32_t)W),y=(int)(idx/(uint32_t)W);
        float gx1=0,gy1=0,gx2=0,gy2=0;
        for(int kk=0;kk<FP_K1;++kk){float sx_=0,sy_=0;
            for(int mm=0;mm<FP_K1;++mm){sx_+=G1[mm]*luma_at(rgb,x+kk-FP_R1,y+mm-FP_R1,W,H,c.input_is_linear);sy_+=G1[mm]*luma_at(rgb,x+mm-FP_R1,y+kk-FP_R1,W,H,c.input_is_linear);}
            gx1+=D1[kk]*sx_;gy1+=D1[kk]*sy_;}
        for(int kk=0;kk<FP_K2;++kk){float sx_=0,sy_=0;
            for(int mm=0;mm<FP_K2;++mm){sx_+=G2[mm]*luma_at(rgb,x+kk-FP_R2,y+mm-FP_R2,W,H,c.input_is_linear);sy_+=G2[mm]*luma_at(rgb,x+mm-FP_R2,y+kk-FP_R2,W,H,c.input_is_linear);}
            gx2+=D2[kk]*sx_;gy2+=D2[kk]*sy_;}
        float g1=hypotf(gx1,gy1),g2=hypotf(gx2,gy2);
        SampleM sm; sm.valid=0; sm.ca_ok=0;
        if(!isfinite(g1)||!isfinite(g2)||!(g1>0.f)){out.samples[cell]=sm;continue;}
        float R=g1/fmaxf(g2,1e-12f),s1=c.sigma_small,s2=c.sigma_large,sb;
        /* Mirror host-side r_step = sum(D1[k<0])/sum(D2[k<0]); D[i] maps to kk=i-r. */
        float sd1=0,sd2=0; for(int i=0;i<FP_R1;++i)sd1+=D1[i]; for(int i=0;i<FP_R2;++i)sd2+=D2[i];
        float rstep=(sd2!=0.f)?sd1/sd2:0.f;
        if(R>=0.995f*rstep)sb=0.f; else if(R<=1.0001f)sb=c.max_coc_px; else {float num=fmaxf(s2*s2-R*R*s1*s1,0.f);sb=fminf(sqrtf(num/(R*R-1.0f)),c.max_coc_px);}
        float coc=fminf(sb*c.sigma_to_coc_scale,c.max_coc_px);
        float nx=gx1/g1,ny=gy1/g1,cx=0.5f*((float)W-1.0f),cy=0.5f*((float)H-1.0f),dx=(float)x-cx,dy=(float)y-cy;
        float len=sqrtf(dx*dx+dy*dy),ux=dx/fmaxf(len,1e-6f),uy=dy/fmaxf(len,1e-6f);
        float r2=(dx*dx+dy*dy)/fmaxf(cx*cx+cy*cy,1.0f),ndotu=nx*ux+ny*uy,c_rt=ndotu*ndotu;
        float zc=dep[(size_t)y*W+x],d=1.0f/fmaxf(zc,c.min_depth_m);
        float dt=0.f,rr=sqrtf(r2); int ca_ok=0;
        if(rr>0.50f&&fabsf(ndotu)>=0.7f){ca_ok=1;double sR=0,sB=0,wR=0,wB=0;
            for(int t=-2;t<=2;++t){float fb_x=(float)x+(float)(t+0.5f)*ux,fb_y=(float)y+(float)(t+0.5f)*uy,fm_x=(float)x+(float)(t-0.5f)*ux,fm_y=(float)y+(float)(t-0.5f)*uy;
                float Rp=sample_ch(rgb,fb_x,fb_y,W,H,c.input_is_linear,0),Rm=sample_ch(rgb,fm_x,fm_y,W,H,c.input_is_linear,0);
                float Bp=sample_ch(rgb,fb_x,fb_y,W,H,c.input_is_linear,2),Bm=sample_ch(rgb,fm_x,fm_y,W,H,c.input_is_linear,2);
                float gR=fabsf(Rp-Rm),gB=fabsf(Bp-Bm);sR+=(double)t*gR;wR+=gR;sB+=(double)t*gB;wB+=gB;}
            if(wR>1e-9&&wB>1e-9)dt=(float)(sR/wR-sB/wB);}
        sm.coc=coc;sm.r2=r2;sm.d=d;sm.nx2=nx*nx;sm.crt=c_rt;sm.dt=dt;sm.valid=1;sm.ca_ok=ca_ok;
        out.samples[cell]=sm;
    }
}

struct FitRes { float focus_disparity,focus_depth_m,blur_slope_k,field_curvature_c,cat_eye_vignette,aperture_aspect,chromatic_aberration_px,residual_rmse_px; int inlier_count; float confidence; };

static FitRes mirror_fit(const MirrorOut& m,const CfgMirror& c){
    FitRes fr{}; 
    /* gather valid samples */
    std::vector<const SampleM*> S; double dmin=1e300,dmax=-1e300; int count=0;
    for(int cell=0;cell<FP_N_CELLS;++cell){if(m.cell_best[cell]==0)continue;const SampleM&sm=m.samples[cell];if(!sm.valid)continue;S.push_back(&sm);double d=sm.d;if(d<dmin)dmin=d;if(d>dmax)dmax=d;++count;}
    if(count<c.min_inliers){fr.focus_disparity=0;fr.focus_depth_m=c.max_depth_m;fr.blur_slope_k=0;fr.field_curvature_c=0;fr.cat_eye_vignette=0;fr.aperture_aspect=1;fr.chromatic_aberration_px=0;fr.residual_rmse_px=0;fr.inlier_count=count;fr.confidence=0;return fr;}
    auto cand_k=[&](double df,double&ok)->double{double k=0,hd=c.huber_delta;
        for(int it=0;it<3;++it){double S1=0,S2=0;for(auto*sm:S){double a=fabs((double)sm->d-df),mm=sm->coc,resid=mm-k*a,w=fmin(1.0,hd/fmax(fabs(resid),1e-9));S1+=w*a*mm;S2+=w*a*a;}k=(S2>1e-12)?fmax(S1/S2,0.0):0.0;}
        double L=0;for(auto*sm:S){double a=fabs((double)sm->d-df),mm=sm->coc,r=mm-k*a,ar=fabs(r);L+=(ar<=hd)?0.5*r*r:hd*(ar-0.5*hd);}ok=k;return L;};
    double lo=dmin,hi=dmax,best_loss=1e300,best_df=lo,best_k=0; const int NB=64;
    for(int b=0;b<NB;++b){double df=(hi>lo)?lo+(hi-lo)*(double)b/(double)(NB-1):lo;double kk;double L=cand_k(df,kk);if(L<best_loss){best_loss=L;best_df=df;best_k=kk;}}
    double step=(hi>lo)?(hi-lo)/(double)(NB-1):0.0,gla=best_df-step,ghi=best_df+step;if(gla<lo)gla=lo;if(ghi>hi)ghi=hi;
    const double gr=0.6180339887498949;double x1=ghi-gr*(ghi-gla),x2=gla+gr*(ghi-gla),f1,f2,k1=0,k2=0;
    for(int it=0;it<16&&ghi>gla;++it){f1=cand_k(x1,k1);f2=cand_k(x2,k2);
        if(f1<f2){ghi=x2;x2=x1;f2=f1;k2=k1;x1=ghi-gr*(ghi-gla);f1=cand_k(x1,k1);}else{gla=x1;x1=x2;f1=f2;k1=k2;x2=gla+gr*(ghi-gla);f2=cand_k(x2,k2);}
        if(f1<best_loss){best_loss=f1;best_df=x1;best_k=k1;}if(f2<best_loss){best_loss=f2;best_df=x2;best_k=k2;}}
    double alpha=best_k*best_df,beta=0,kfit=best_k,d_f=best_df,cfield=0,ct=4.685*0.15,res2_acc=0,inl_acc=0;
    for(int iter=0;iter<12;++iter){
        if(iter==8){double mres=0;for(auto*sm:S){double sgn=((d_f+cfield*sm->r2-sm->d)>=0)?1:-1;mres+=sgn*sm->coc-(alpha+beta*sm->r2-kfit*sm->d);}double mean=mres/count,madsum=0;for(auto*sm:S){double sgn=((d_f+cfield*sm->r2-sm->d)>=0)?1:-1;madsum+=fabs((sgn*sm->coc-(alpha+beta*sm->r2-kfit*sm->d))-mean);}ct=4.685*fmax(madsum/count,0.15);}
        double S00=0,S01=0,S02=0,S11=0,S12=0,S22=0,T0=0,T1=0,T2=0,r2s=0,inl=0;
        for(auto*sm:S){double mm=sm->coc,rr2=sm->r2,dd=sm->d,sgn=((d_f+cfield*rr2-dd)>=0)?1:-1,o=sgn*mm,pred=alpha+beta*rr2-kfit*dd,res=o-pred,wgt;
            if(iter<8)wgt=fmin(1.0,(double)c.huber_delta/fmax(fabs(res),1e-9));else{double ar=fabs(res);wgt=(ar<ct)?(1.0-(res*res)/(ct*ct)):0.0;wgt=wgt*wgt;}
            double nd=-dd;S00+=wgt;S01+=wgt*rr2;S02+=wgt*nd;S11+=wgt*rr2*rr2;S12+=wgt*rr2*nd;S22+=wgt*nd*nd;T0+=wgt*o;T1+=wgt*rr2*o;T2+=wgt*nd*o;if(wgt>0){r2s+=res*res;inl+=1;}}
        res2_acc=r2s;inl_acc=inl;
        double A[3][3]={{S00+1e-9,S01,S02},{S01,S11+1e-9,S12},{S02,S12,S22+1e-9}},bv[3]={T0,T1,T2};
        for(int col=0;col<3;++col){int piv=col;for(int rr=col+1;rr<3;++rr)if(fabs(A[rr][col])>fabs(A[piv][col]))piv=rr;if(piv!=col){for(int cc=col;cc<3;++cc)std::swap(A[col][cc],A[piv][cc]);std::swap(bv[col],bv[piv]);}if(fabs(A[col][col])<1e-15)continue;for(int rr=col+1;rr<3;++rr){double f=A[rr][col]/A[col][col];for(int cc=col;cc<3;++cc)A[rr][cc]-=f*A[col][cc];bv[rr]-=f*bv[col];}}
        double sol[3]={0,0,0};for(int row=2;row>=0;--row){if(fabs(A[row][row])<1e-15){sol[row]=0;continue;}double s=bv[row];for(int cc=row+1;cc<3;++cc)s-=A[row][cc]*sol[cc];sol[row]=s/A[row][row];}
        alpha=sol[0];beta=sol[1];kfit=sol[2];if(kfit<0)kfit=0;if(kfit>1e-6){d_f=alpha/kfit;cfield=fmin(fmax(beta/kfit,-2.0),2.0);}else cfield=0;
    }
    double rmse=sqrt(res2_acc/fmax(inl_acc,1.0)),ifr=inl_acc/count,conf=ifr*exp(-rmse/fmax(2.0*c.huber_delta,1e-3));conf=fmin(fmax(conf,0.0),1.0);
    double catn=0,catrad=0,cattan=0,cattann=0,aspn=0,aspx=0,aspy=0,aspny=0,canum=0,caden=0;
    for(auto*sm:S){double mm=sm->coc,rr2=sm->r2,rr=sqrt(rr2);if(rr>0.55&&mm>0.5){if(sm->crt>=0.7){catn+=1;catrad+=mm;}else if(sm->crt<=0.3){cattann+=1;cattan+=mm;}}if(mm>0.5){if(sm->nx2>=0.7f){aspn+=1;aspx+=mm;}else if(sm->nx2<=0.3f){aspny+=1;aspy+=mm;}}if(sm->ca_ok){canum+=rr*sm->dt;caden+=rr2;}}
    fr.focus_disparity=(float)d_f;
    double fd=(d_f>1e-6)?(1.0/d_f):(double)c.max_depth_m;if(fd<(double)c.min_depth_m)fd=c.min_depth_m;if(fd>(double)c.max_depth_m)fd=c.max_depth_m;fr.focus_depth_m=(float)fd;
    fr.blur_slope_k=(float)kfit;fr.field_curvature_c=(float)cfield;
    if(catn>0&&cattann>0){double vig=1.0-(catrad/catn)/fmax(cattan/cattann,1e-4);fr.cat_eye_vignette=(float)fmin(fmax(vig,0.0),1.0);}else fr.cat_eye_vignette=0;
    if(aspn>0&&aspny>0){fr.aperture_aspect=(float)fmin(fmax((aspx/aspn)/fmax(aspy/aspny,1e-4),0.25),4.0);}else fr.aperture_aspect=1;
    fr.chromatic_aberration_px=(float)(canum/fmax(caden,1e-6));fr.residual_rmse_px=(float)rmse;fr.inlier_count=(int)inl_acc;fr.confidence=(float)conf;
    return fr;
}

/* ------------------------------------------------------------------ */
/* Synthetic thin-lens scene (linear RGB input)                        */
/* ------------------------------------------------------------------ */
static float erf_approx(float x){ /* Abramowitz-Stegun 7.1.26 */
    float s=x<0?-1.f:1.f;x=fabsf(x);float t=1.f/(1.f+0.3275911f*x);
    float y=1.f-((((1.0614054f*t-1.4531520f)*t+1.4214137f)*t-0.2844967f)*t+0.2548295f)*t*expf(-x*x);return s*y;
}
static void gen_scene(int W,int H,std::vector<float>& rgb,std::vector<float>& dep,float d_focus,float k_blur,float c_field){
    rgb.assign((size_t)W*H*3,0.f);dep.assign((size_t)W*H,0.f);
    const int P=64; const float base_sigma=0.05f;
    float cx=0.5f*(W-1),cy=0.5f*(H-1);
    for(int y=0;y<H;++y)for(int x=0;x<W;++x){
        size_t id=(size_t)y*W+x;
        /* depth: horizontal bands with disparities symmetric around d_focus */
        int band=(y*5)/H; float ds[5]={d_focus-0.30f,d_focus-0.15f,d_focus,d_focus+0.15f,d_focus+0.30f};
        float d=ds[band]; if(d<0.05f)d=0.05f; dep[id]=1.0f/d;
        float dxp=(float)x-cx,dyp=(float)y-cy,r2=(dxp*dxp+dyp*dyp)/fmaxf(cx*cx+cy*cy,1.f);
        /* field curvature shifts the LOCAL focal plane quadratically with radius,
         * so blur follows |d - (d_focus + c*r2)| -- keeps the IRLS model linear. */
        float dloc=d_focus+c_field*r2;
        float sigma=fmaxf(base_sigma,k_blur*fabsf(d-dloc)); sigma=fminf(sigma,18.f);
        /* erf-blurred square wave along x only (vertical bars): sharp edges give
         * unbiased winner selection without a blur floor biasing the fit. */
        auto sq=[&](float u)->float{ /* blurred value of (-1)^floor(u/P) at u */
            float sg=fmaxf(sigma,1e-6f); /* guard sigma==0 (base_sigma=0) */
            float kmin=floorf((u-6.f*sg)/(float)P)-1,kmax=floorf((u+6.f*sg)/(float)P)+1;float acc=0;
            for(int k=(int)kmin;k<=(int)kmax;++k){float lo=k*(float)P,hi=(k+1)*(float)P;float pol=((k%2)==0)?1.f:-1.f;acc+=pol*0.5f*(erf_approx((u-lo)/(sg*1.41421356f))-erf_approx((u-hi)/(sg*1.41421356f)));}
            return acc;};
        /* half-pixel phase: with P dividing the grid, exact bar boundaries would
         * land on integer pixels and degenerate at sigma~0. */
        float vx=sq((float)x);
        /* Slight contrast slope breaks gradient-magnitude ties deterministically;
         * amplitude kept clip-safe so the +-CA shift never saturates/erfs away
         * edge contrast (base deviation centered on 0 around mid-gray). */
        float slope=1.f+0.2f*((float)x/(float)W-0.5f);
        float v=0.5f+0.35f*vx*slope; /* stays within ~[0.115,0.885] */
        /* mild radial CA: shift R outward / B inward along radial off-axis.
         * Amplitude small enough that v+-ca never leaves [0,1] (no clipping). */
        float len=sqrtf(dxp*dxp+dyp*dyp),ux=len>1e-6?dxp/len:0.f;
        float ca=0.1f*(r2>0.25f?1.f:0.f)*ux;
        rgb[id*3+0]=v+ca;
        rgb[id*3+1]=v;
        rgb[id*3+2]=v-ca;
    }
}

/* ------------------------------------------------------------------ */
static void run_parity(int W,int H){
    FditOpticalFingerprintConfig cfg; fdit_optical_fingerprint_default_config(&cfg); cfg.input_is_linear=1; cfg.min_inliers=8; cfg.grad_thresh=0.02f;
    std::vector<float> rgb,dep; gen_scene(W,H,rgb,dep,0.5f,6.0f,0.15f);
    float *d_rgb,*d_dep,*d_coc; FditOpticalFingerprintResult res; memset(&res,0,sizeof res);
    cuda_check(cudaMalloc(&d_rgb,rgb.size()*sizeof(float)),"malloc rgb");
    cuda_check(cudaMalloc(&d_dep,dep.size()*sizeof(float)),"malloc dep");
    cuda_check(cudaMalloc(&d_coc,(size_t)W*H*sizeof(float)),"malloc coc");
    cuda_check(cudaMemcpy(d_rgb,rgb.data(),rgb.size()*sizeof(float),cudaMemcpyHostToDevice),"h2d rgb");
    cuda_check(cudaMemcpy(d_dep,dep.data(),dep.size()*sizeof(float),cudaMemcpyHostToDevice),"h2d dep");
    int32_t rc=fdit_optical_fingerprint_estimate_f32(d_rgb,d_dep,W,H,&cfg,&res,d_coc,0);
    CHECK_MSG(rc==0,"estimate returned success");
    std::vector<float> coc((size_t)W*H); cuda_check(cudaMemcpy(coc.data(),d_coc,coc.size()*sizeof(float),cudaMemcpyDeviceToHost),"d2h coc");
    /* CPU mirror */
    float G1[FP_K1],D1[FP_K1],G2[FP_K2],D2[FP_K2]; build_kernels(cfg.sigma_small,FP_R1,G1,D1); build_kernels(cfg.sigma_large,FP_R2,G2,D2);
    CfgMirror cm{cfg.sigma_small,cfg.sigma_large,cfg.grad_thresh,cfg.min_depth_m,cfg.max_depth_m,cfg.max_coc_px,cfg.sigma_to_coc_scale,cfg.huber_delta,cfg.min_inliers,cfg.input_is_linear};
    MirrorOut mo; mirror_scan(rgb,dep,W,H,cm,G1,D1,mo); mirror_measure(rgb,dep,W,H,cm,G1,D1,G2,D2,mo); FitRes fr=mirror_fit(mo,cm);
    double e_fd=fabs(res.focus_disparity-fr.focus_disparity),e_k=fabs(res.blur_slope_k-fr.blur_slope_k),e_rmse=fabs(res.residual_rmse_px-fr.residual_rmse_px);
    double e_vig=fabs(res.cat_eye_vignette-fr.cat_eye_vignette),e_asp=fabs(res.aperture_aspect-fr.aperture_aspect);
    CHECK_MSG(e_fd<1e-3,"focus_disparity parity < 1e-3"); CHECK_MSG(e_k<1e-3,"blur_slope_k parity < 1e-3"); CHECK_MSG(e_rmse<1e-3,"rmse parity < 1e-3");
    CHECK_MSG(e_vig<1e-3,"cat_eye_vignette parity < 1e-3"); CHECK_MSG(e_asp<1e-3,"aperture_aspect parity < 1e-3");
    /* signed CoC map parity using GPU-fitted params (formula-level) */
    float k=res.blur_slope_k,df=res.focus_disparity,c=res.field_curvature_c,maxc=cfg.max_coc_px,mind=cfg.min_depth_m;
    float cx=0.5f*(W-1),cy=0.5f*(H-1),max_err=0.f;
    for(int y=0;y<H;++y)for(int x=0;x<W;++x){size_t id=(size_t)y*W+x;float z=dep[id];float exp_v;
        if(!isfinite(z))exp_v=0.f;else{float d=1.0f/fmaxf(z,mind);float dxp=(float)x-cx,dy=(float)y-cy,r2=(dxp*dxp+dy*dy)/fmaxf(cx*cx+cy*cy,1.f);exp_v=k*(df+c*r2-d);exp_v=fminf(fmaxf(exp_v,-maxc),maxc);}
        max_err=fmaxf(max_err,fabsf(coc[id]-exp_v));}
    CHECK_MSG(max_err<1e-5,"signed CoC map parity < 1e-5");
    /* ground-truth recovery */
    CHECK_MSG(fabs(res.focus_disparity-0.5f)<0.05f*0.5f,"d_focus recovery < 5%");
    CHECK_MSG(fabs(res.blur_slope_k-6.0f)<0.05f*6.0f,"k_blur recovery < 5%");
    cudaFree(d_rgb);cudaFree(d_dep);cudaFree(d_coc);
}

static void test_layout_defaults_errors(){
    CHECK(sizeof(FditOpticalFingerprintConfig)==40); CHECK(alignof(FditOpticalFingerprintConfig)==4);
    CHECK(sizeof(FditOpticalFingerprintResult)==40); CHECK(alignof(FditOpticalFingerprintResult)==4);
    FditOpticalFingerprintConfig cfg; fdit_optical_fingerprint_default_config(&cfg);
    CHECK(cfg.sigma_small==1.25f&&cfg.sigma_large==3.0f&&cfg.grad_thresh==0.02f&&cfg.min_depth_m==0.05f);
    CHECK(cfg.max_depth_m==200.0f&&cfg.max_coc_px==24.0f&&cfg.sigma_to_coc_scale==1.0f&&cfg.huber_delta==0.75f);
    CHECK(cfg.min_inliers==16&&cfg.input_is_linear==0);
    fdit_optical_fingerprint_default_config(nullptr); /* NULL-safe */
    float buf[64*64*3]; float dep[64*64]; FditOpticalFingerprintResult res; float coc[64*64];
    CHECK(fdit_optical_fingerprint_estimate_f32(nullptr,dep,64,64,&cfg,&res,coc,0)==-1);
    CHECK(fdit_optical_fingerprint_estimate_f32(buf,nullptr,64,64,&cfg,&res,coc,0)==-1);
    CHECK(fdit_optical_fingerprint_estimate_f32(buf,dep,64,64,nullptr,&res,coc,0)==-1);
    CHECK(fdit_optical_fingerprint_estimate_f32(buf,dep,64,64,&cfg,nullptr,nullptr,0)==-1);
    CHECK(fdit_optical_fingerprint_estimate_f32(buf,dep,16,64,&cfg,&res,coc,0)==-2); /* width<32 */
    FditOpticalFingerprintConfig bad=cfg; bad.sigma_small=0.1f; CHECK(fdit_optical_fingerprint_estimate_f32(buf,dep,64,64,&bad,&res,coc,0)==-2);
    bad=cfg;bad.input_is_linear=2;CHECK(fdit_optical_fingerprint_estimate_f32(buf,dep,64,64,&bad,&res,coc,0)==-2);
    CHECK(fdit_optical_fingerprint_estimate_f32((const float*)((const char*)buf+2),dep,64,64,&cfg,&res,coc,0)==-2); /* misaligned rgb ptr */
}

static void test_graph_and_leak(){
    int W=512,H=512; std::vector<float> rgb,dep; gen_scene(W,H,rgb,dep,0.5f,6.0f,0.15f);
    FditOpticalFingerprintConfig cfg; fdit_optical_fingerprint_default_config(&cfg); cfg.input_is_linear=1; cfg.min_inliers=8;
    float *d_rgb,*d_dep,*d_coc1,*d_coc2; cuda_check(cudaMalloc(&d_rgb,rgb.size()*sizeof(float)),"m1");
    cuda_check(cudaMalloc(&d_dep,dep.size()*sizeof(float)),"m2");
    cuda_check(cudaMalloc(&d_coc1,(size_t)W*H*sizeof(float)),"m3"); cuda_check(cudaMalloc(&d_coc2,(size_t)W*H*sizeof(float)),"m4");
    cuda_check(cudaMemcpy(d_rgb,rgb.data(),rgb.size()*sizeof(float),cudaMemcpyHostToDevice),"h1");
    cuda_check(cudaMemcpy(d_dep,dep.data(),dep.size()*sizeof(float),cudaMemcpyHostToDevice),"h2");
    /* poison outputs */
    std::vector<float> poison((size_t)W*H,std::numeric_limits<float>::quiet_NaN()); auto ph=poison; 
    cuda_check(cudaMemcpy(d_coc1,ph.data(),ph.size()*sizeof(float),cudaMemcpyHostToDevice),"p1");
    cuda_check(cudaMemcpy(d_coc2,ph.data(),ph.size()*sizeof(float),cudaMemcpyHostToDevice),"p2");
    /* direct run (out_result==NULL) */
    int32_t rc=fdit_optical_fingerprint_estimate_f32(d_rgb,d_dep,W,H,&cfg,nullptr,d_coc1,0); CHECK(rc==0); cudaDeviceSynchronize();
    std::vector<float> c1((size_t)W*H); cuda_check(cudaMemcpy(c1.data(),d_coc1,c1.size()*sizeof(float),cudaMemcpyDeviceToHost),"g1");
    /* graph capture & replay */
    cudaStream_t st; cuda_check(cudaStreamCreate(&st),"stream");
    cudaGraph_t graph;
    cuda_check(cudaStreamBeginCapture(st,cudaStreamCaptureModeGlobal),"begincap");
    rc=fdit_optical_fingerprint_estimate_f32(d_rgb,d_dep,W,H,&cfg,nullptr,d_coc2,st); CHECK(rc==0);
    cuda_check(cudaStreamEndCapture(st,&graph),"endcap"); CHECK(graph!=nullptr);
    cudaGraphExec_t gexec; cuda_check(cudaGraphInstantiate(&gexec,graph,nullptr,nullptr,0),"inst");
    cuda_check(cudaGraphLaunch(gexec,st),"launch"); cuda_check(cudaStreamSynchronize(st),"sync");
    std::vector<float> c2((size_t)W*H); cuda_check(cudaMemcpy(c2.data(),d_coc2,c2.size()*sizeof(float),cudaMemcpyDeviceToHost),"g2");
    bool bitexact=true; for(size_t i=0;i<c1.size();++i){uint32_t a,b;memcpy(&a,&c1[i],4);memcpy(&b,&c2[i],4);if(a!=b){bitexact=false;break;}}
    CHECK_MSG(bitexact,"graph replay bit-exact vs direct run");
    cudaGraphExecDestroy(gexec);cudaGraphDestroy(graph);cudaStreamDestroy(st);
    cudaFree(d_rgb);cudaFree(d_dep);cudaFree(d_coc1);cudaFree(d_coc2);
}

static void test_latency_leak(){
    const int W=6240,H=4160; size_t npix=(size_t)W*H;
    std::vector<float> rgb(npix*3,0.5f),dep(npix,2.0f);
    float *d_rgb,*d_dep,*d_coc; FditOpticalFingerprintResult res;
    cuda_check(cudaMalloc(&d_rgb,npix*3*sizeof(float)),"Lrgb"); cuda_check(cudaMalloc(&d_dep,npix*sizeof(float)),"Ldep"); cuda_check(cudaMalloc(&d_coc,npix*sizeof(float)),"Lcoc");
    cuda_check(cudaMemcpy(d_rgb,rgb.data(),npix*3*sizeof(float),cudaMemcpyHostToDevice),"Lh1");
    cuda_check(cudaMemcpy(d_dep,dep.data(),npix*sizeof(float),cudaMemcpyHostToDevice),"Lh2");
    FditOpticalFingerprintConfig cfg; fdit_optical_fingerprint_default_config(&cfg); cfg.input_is_linear=1; cfg.min_inliers=8;
    /* warm-up */
    int32_t rc=fdit_optical_fingerprint_estimate_f32(d_rgb,d_dep,W,H,&cfg,&res,d_coc,0); CHECK(rc==0); cudaDeviceSynchronize();
    size_t free_a,total_a; cuda_check(cudaMemGetInfo(&free_a,&total_a),"mg0");
    double best=1e9;
    for(int cyc=0;cyc<3;++cyc){
        cudaDeviceSynchronize(); size_t f0,t0; cuda_check(cudaMemGetInfo(&f0,&t0),"mga");
        auto t0s=std::chrono::high_resolution_clock::now();
        rc=fdit_optical_fingerprint_estimate_f32(d_rgb,d_dep,W,H,&cfg,&res,d_coc,0); CHECK(rc==0); cudaDeviceSynchronize();
        auto t1s=std::chrono::high_resolution_clock::now(); double ms=std::chrono::duration<double,std::milli>(t1s-t0s).count(); best=fmin(best,ms);
        size_t f1,t1; cuda_check(cudaMemGetInfo(&f1,&t1),"mgb");
        CHECK_MSG((long long)(f0-f1)==0,"0 B VRAM delta across cycle"); (void)t0;(void)t1;
    }
    CHECK_MSG(best<15.0,"26MP latency < 15ms"); (void)free_a;(void)total_a;
    cudaFree(d_rgb);cudaFree(d_dep);cudaFree(d_coc);
}

/* ------------------------------------------------------------------ */
/* Overlap rejection + NaN robustness + 26MP texture coverage          */
/* ------------------------------------------------------------------ */
static void test_overlap_reject(){
    const int W=64,H=64; size_t npix=(size_t)W*H;
    std::vector<float> rgb(npix*3,0.5f),dep(npix,2.0f),coc(npix,0.f);
    float *d_rgb,*d_dep,*d_coc; FditOpticalFingerprintResult res; memset(&res,0,sizeof res);
    cuda_check(cudaMalloc(&d_rgb,npix*3*sizeof(float)),"ovrgb");
    cuda_check(cudaMalloc(&d_dep,npix*sizeof(float)),"ovdep");
    cuda_check(cudaMalloc(&d_coc,npix*sizeof(float)),"ovcoc");
    cuda_check(cudaMemcpy(d_rgb,rgb.data(),npix*3*sizeof(float),cudaMemcpyHostToDevice),"ovh1");
    cuda_check(cudaMemcpy(d_dep,dep.data(),npix*sizeof(float),cudaMemcpyHostToDevice),"ovh2");
    std::vector<float> poison(npix,std::numeric_limits<float>::quiet_NaN());
    cuda_check(cudaMemcpy(d_coc,poison.data(),npix*sizeof(float),cudaMemcpyHostToDevice),"ovp");
    FditOpticalFingerprintConfig cfg; fdit_optical_fingerprint_default_config(&cfg); cfg.input_is_linear=1; cfg.min_inliers=8;
    CHECK_MSG(fdit_optical_fingerprint_estimate_f32(d_rgb,d_dep,W,H,&cfg,&res,(float*)((char*)d_dep+(npix/2)*sizeof(float)),0)==-2,"coc/depth overlap rejected");
    CHECK_MSG(fdit_optical_fingerprint_estimate_f32(d_rgb,d_dep,W,H,&cfg,&res,(float*)((char*)d_rgb+npix*sizeof(float)),0)==-2,"coc/rgb overlap rejected");
    CHECK_MSG(fdit_optical_fingerprint_estimate_f32(d_rgb,d_dep,W,H,&cfg,&res,d_coc,0)==0,"clean disjoint run ok");
    cudaDeviceSynchronize();
    cuda_check(cudaMemcpy(coc.data(),d_coc,npix*sizeof(float),cudaMemcpyDeviceToHost),"ovd2h");
    bool any_nan=false; for(size_t i=0;i<npix;++i) if(std::isnan(coc[i])) any_nan=true;
    CHECK_MSG(!any_nan,"no NaN remains in overwritten CoC map");
    cudaFree(d_rgb);cudaFree(d_dep);cudaFree(d_coc);
}

static void test_nan_inputs(){
    const int W=64,H=64; size_t npix=(size_t)W*H;
    std::vector<float> rgb,dep; gen_scene(W,H,rgb,dep,0.5f,6.0f,0.15f);
    for(size_t i=0;i<npix*3;i+=7) rgb[i]=std::numeric_limits<float>::quiet_NaN();
    for(size_t i=0;i<npix;i+=5) dep[i]=std::numeric_limits<float>::quiet_NaN();
    float *d_rgb,*d_dep,*d_coc; FditOpticalFingerprintResult res; memset(&res,0,sizeof res);
    cuda_check(cudaMalloc(&d_rgb,npix*3*sizeof(float)),"nnrgb");
    cuda_check(cudaMalloc(&d_dep,npix*sizeof(float)),"nndep");
    cuda_check(cudaMalloc(&d_coc,npix*sizeof(float)),"nncoc");
    cuda_check(cudaMemcpy(d_rgb,rgb.data(),npix*3*sizeof(float),cudaMemcpyHostToDevice),"nnh1");
    cuda_check(cudaMemcpy(d_dep,dep.data(),npix*sizeof(float),cudaMemcpyHostToDevice),"nnh2");
    std::vector<float> poison(npix,std::numeric_limits<float>::quiet_NaN());
    cuda_check(cudaMemcpy(d_coc,poison.data(),npix*sizeof(float),cudaMemcpyHostToDevice),"nnp");
    FditOpticalFingerprintConfig cfg; fdit_optical_fingerprint_default_config(&cfg); cfg.input_is_linear=1; cfg.min_inliers=8;
    int32_t rc=fdit_optical_fingerprint_estimate_f32(d_rgb,d_dep,W,H,&cfg,&res,d_coc,0);
    CHECK_MSG(rc==0,"NaN inputs still return success"); cudaDeviceSynchronize();
    const float fv[8]={res.focus_disparity,res.focus_depth_m,res.blur_slope_k,res.field_curvature_c,
                       res.cat_eye_vignette,res.aperture_aspect,res.chromatic_aberration_px,res.residual_rmse_px};
    bool all_fin=true; for(int i=0;i<8;++i) if(std::isnan(fv[i])||!std::isfinite(fv[i])) all_fin=false;
    CHECK_MSG(all_fin,"all result fields finite despite NaN inputs");
    CHECK_MSG(res.focus_depth_m>=cfg.min_depth_m&&res.focus_depth_m<=cfg.max_depth_m,"focus depth within clamp range");
    std::vector<float> coc(npix); cuda_check(cudaMemcpy(coc.data(),d_coc,npix*sizeof(float),cudaMemcpyDeviceToHost),"nnd2h");
    bool any_nan=false; for(size_t i=0;i<npix;++i) if(std::isnan(coc[i])) any_nan=true;
    CHECK_MSG(!any_nan,"CoC map free of NaN with NaN inputs");
    cudaFree(d_rgb);cudaFree(d_dep);cudaFree(d_coc);
}

static void test_nan_config(){
    const int W=64,H=64; size_t npix=(size_t)W*H;
    std::vector<float> rgb(npix*3,0.5f),dep(npix,2.0f),coc(npix,0.f);
    float *d_rgb,*d_dep,*d_coc; FditOpticalFingerprintResult res; memset(&res,0,sizeof res);
    cuda_check(cudaMalloc(&d_rgb,npix*3*sizeof(float)),"ncrgb");
    cuda_check(cudaMalloc(&d_dep,npix*sizeof(float)),"ncdep");
    cuda_check(cudaMalloc(&d_coc,npix*sizeof(float)),"nccoc");
    cuda_check(cudaMemcpy(d_rgb,rgb.data(),npix*3*sizeof(float),cudaMemcpyHostToDevice),"nch1");
    cuda_check(cudaMemcpy(d_dep,dep.data(),npix*sizeof(float),cudaMemcpyHostToDevice),"nch2");
    FditOpticalFingerprintConfig cfg; fdit_optical_fingerprint_default_config(&cfg); cfg.input_is_linear=1; cfg.min_inliers=8;
    const float nanv=std::numeric_limits<float>::quiet_NaN();
    for(int i=0;i<8;++i){
        /* first 8 floats of the POD are exactly the validated scalar fields */
        FditOpticalFingerprintConfig bad=cfg; ((float*)&bad)[i]=nanv;
        CHECK_MSG(fdit_optical_fingerprint_estimate_f32(d_rgb,d_dep,W,H,&bad,&res,d_coc,0)==-2,"NaN config field rejected (-2)");
    }
    CHECK_MSG(fdit_optical_fingerprint_estimate_f32(d_rgb,d_dep,W,H,&cfg,&res,d_coc,0)==0,"clean config still succeeds");
    cudaDeviceSynchronize();
    cudaFree(d_rgb);cudaFree(d_dep);cudaFree(d_coc);
}

static void test_26mp_texture(){
    const int W=6240,H=4160; size_t npix=(size_t)W*H;
    std::vector<float> rgb(npix*3),dep(npix),coc(npix,std::numeric_limits<float>::quiet_NaN());
    for(size_t i=0;i<npix;++i){
        int x=(int)(i%(size_t)W),y=(int)(i/(size_t)W);
        unsigned h=(unsigned)x*2654435761u^((unsigned)y*2246822519u);
        float noise=(float)((h>>8)&1023)*(1.f/1023.f);
        float block=(((x/9)^(y/7))&1)?0.9f:0.1f;
        rgb[i*3+0]=0.5f*noise+0.5f*block; rgb[i*3+1]=noise; rgb[i*3+2]=block;
        float u=(float)x/(float)(W-1),v=(float)y/(float)(H-1);
        dep[i]=0.25f+1.75f*(0.5f*u+0.5f*v);
    }
    float *d_rgb,*d_dep,*d_coc; FditOpticalFingerprintResult res; memset(&res,0,sizeof res);
    cuda_check(cudaMalloc(&d_rgb,npix*3*sizeof(float)),"txrgb");
    cuda_check(cudaMalloc(&d_dep,npix*sizeof(float)),"txdep");
    cuda_check(cudaMalloc(&d_coc,npix*sizeof(float)),"txcoc");
    cuda_check(cudaMemcpy(d_rgb,rgb.data(),npix*3*sizeof(float),cudaMemcpyHostToDevice),"txh1");
    cuda_check(cudaMemcpy(d_dep,dep.data(),npix*sizeof(float),cudaMemcpyHostToDevice),"txh2");
    cuda_check(cudaMemcpy(d_coc,coc.data(),npix*sizeof(float),cudaMemcpyHostToDevice),"txp"); /* poison */
    FditOpticalFingerprintConfig cfg; fdit_optical_fingerprint_default_config(&cfg); cfg.input_is_linear=1; cfg.min_inliers=8;
    int32_t rc=fdit_optical_fingerprint_estimate_f32(d_rgb,d_dep,W,H,&cfg,&res,d_coc,0);
    CHECK_MSG(rc==0,"26MP texture run ok"); cudaDeviceSynchronize();
    CHECK_MSG(!std::isnan(res.focus_disparity)&&std::isfinite(res.blur_slope_k),"26MP results finite");
    cuda_check(cudaMemcpy(coc.data(),d_coc,npix*sizeof(float),cudaMemcpyDeviceToHost),"txd2h");
    bool any_nan=false; for(size_t i=0;i<npix;++i) if(std::isnan(coc[i])){any_nan=true;break;}
    CHECK_MSG(!any_nan,"26MP CoC map fully overwritten (no NaN left)");
    cudaFree(d_rgb);cudaFree(d_dep);cudaFree(d_coc);
}

int main(){
    test_layout_defaults_errors();
    run_parity(512,512);
    test_graph_and_leak();
    test_overlap_reject();
    test_nan_inputs();
    test_nan_config();
    test_26mp_texture();
    test_latency_leak();
    if(g_failures==0){printf("ALL OPTICAL FINGERPRINT TESTS PASSED\n");return 0;}
    printf("%d FAILURE(S)\n",g_failures);return 1;
}
