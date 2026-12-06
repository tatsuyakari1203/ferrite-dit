/*
 * Standalone ZERO-Python / ZERO-PyTorch FLUX.3 CLI & Parity Verifier (Win + Linux).
 */
#include "ferrite_dit_api.h"

#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <string>
#include <vector>

static bool read_bin(const std::string& path, std::vector<uint8_t>& buf) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    if (sz <= 0) { fclose(f); return false; }
    fseek(f, 0, SEEK_SET);
    buf.resize(static_cast<size_t>(sz));
    size_t got = fread(buf.data(), 1, buf.size(), f);
    fclose(f);
    return got == buf.size();
}

int main(int argc, char** argv) {
    std::string ckpt;
    std::string dump_dir;
    std::string attn_str = "sage";
    float sol_tau = 0.50f;
    float sparge_sim = 0.55f;
    int32_t sol_keep_boundary = 1;
    int32_t lat_h = 64, lat_w = 64, txt_len = 77, steps = 4;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--safetensors" && i + 1 < argc) ckpt = argv[++i];
        else if (a == "--verify-dump" && i + 1 < argc) dump_dir = argv[++i];
        else if (a == "--attn" && i + 1 < argc) attn_str = argv[++i];
        else if (a == "--sol-tau" && i + 1 < argc) sol_tau = static_cast<float>(atof(argv[++i]));
        else if (a == "--sparge-sim" && i + 1 < argc) sparge_sim = static_cast<float>(atof(argv[++i]));
        else if (a == "--sol-keep-boundary" && i + 1 < argc) sol_keep_boundary = atoi(argv[++i]);
        else if (a == "--lat-h" && i + 1 < argc) lat_h = atoi(argv[++i]);
        else if (a == "--lat-w" && i + 1 < argc) lat_w = atoi(argv[++i]);
        else if (a == "--txt-len" && i + 1 < argc) txt_len = atoi(argv[++i]);
        else if (a == "--steps" && i + 1 < argc) steps = atoi(argv[++i]);
    }
    if (ckpt.empty()) {
        fprintf(stderr, "Usage: %s --safetensors <flux3.safetensors> [--attn bf16|sage|sol|sparge] [--sol-tau 0.50] [--sparge-sim 0.55] [--sol-keep-boundary 1] [--verify-dump <dir>] [--lat-h 64 --lat-w 64 --txt-len 77 --steps 4]\n", argv[0]);
        return 2;
    }
    int32_t attn_mode = FDIT_ATTN_SAGE_INT8;
    if (attn_str == "bf16") attn_mode = FDIT_ATTN_BF16_FA2;
    else if (attn_str == "sage") attn_mode = FDIT_ATTN_SAGE_INT8;
    else if (attn_str == "sol") attn_mode = FDIT_ATTN_SAGE_INT8_SOL;
    else if (attn_str == "sparge") attn_mode = FDIT_ATTN_SAGE_INT8_SPARGE;
    else { fprintf(stderr, "Unknown --attn '%s' (expected bf16|sage|sol|sparge)\n", attn_str.c_str()); return 2; }

    size_t free0 = 0, total0 = 0;
    cudaMemGetInfo(&free0, &total0);

    FditFlux3Engine* eng = nullptr;
    int32_t rc = fdit_flux3_create(ckpt.c_str(), &eng);
    if (rc != 0) {
        fprintf(stderr, "fdit_flux3_create failed: rc=%d\n", rc);
        return 1;
    }
    fdit_flux3_set_attn_mode(eng, attn_mode, sol_tau, sol_keep_boundary);
    fdit_flux3_set_sparge_sim(eng, sparge_sim);
    FditFlux3Stats st{};
    fdit_flux3_get_stats(eng, &st);
    printf("[LOAD] %.1f ms | arch=FLUX.%d | I8=%d W6A8=%d W4A8=%d NVFP4=%d BF16=%d | H=%d heads=%d depth=%d+%d txt_dim=%d flow_map=%d | attn=%s (tau=%.2f bnd=%d) | weights=%.1f MiB\n",
           st.load_ms, st.arch, st.i8_layers, st.w6a8_layers, st.w4a8_layers, st.nvfp4_layers, st.bf16_layers,
           st.hidden_size, st.num_heads, st.depth_early, st.depth_single, st.txt_in_dim, st.flow_map,
           attn_str.c_str(), sol_tau, sol_keep_boundary,
           static_cast<double>(st.weights_vram_bytes) / (1024.0 * 1024.0));

    float timestep = 1.0f, next_sigma = 0.0f;
    std::vector<uint8_t> hx, htxt, href;
    if (!dump_dir.empty()) {
        FILE* mf = fopen((dump_dir + "/meta.txt").c_str(), "r");
        if (!mf || fscanf(mf, "%d %d %d %f %f", &lat_h, &lat_w, &txt_len, &timestep, &next_sigma) < 4) {
            fprintf(stderr, "Failed to read %s/meta.txt\n", dump_dir.c_str());
            if (mf) fclose(mf);
            fdit_flux3_destroy(eng);
            return 1;
        }
        fclose(mf);
        if (!read_bin(dump_dir + "/x.bin", hx) ||
            !read_bin(dump_dir + "/txt.bin", htxt) ||
            !read_bin(dump_dir + "/ref_out.bin", href)) {
            fprintf(stderr, "Failed to read x.bin / txt.bin / ref_out.bin in %s\n", dump_dir.c_str());
            fdit_flux3_destroy(eng);
            return 1;
        }
        printf("[VERIFY] dump=%s | lat=%dx%d (%dpx x %dpx) txt_len=%d t=%.6f next_t=%.6f\n",
               dump_dir.c_str(), lat_h, lat_w, lat_h * 16, lat_w * 16, txt_len, timestep, next_sigma);
    } else {
        hx.assign(static_cast<size_t>(128) * lat_h * lat_w * 2, 0x3cu);
        htxt.assign(static_cast<size_t>(txt_len) * static_cast<size_t>(st.txt_in_dim) * 2, 0x3cu);
    }

    size_t x_bytes = static_cast<size_t>(128) * lat_h * lat_w * 2;
    size_t txt_bytes = static_cast<size_t>(txt_len) * static_cast<size_t>(st.txt_in_dim) * 2;
    void *dx = nullptr, *dtxt = nullptr, *dout = nullptr;
    cudaMalloc(&dx, x_bytes);
    cudaMalloc(&dtxt, txt_bytes);
    cudaMalloc(&dout, x_bytes);
    cudaMemcpy(dx, hx.data(), x_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dtxt, htxt.data(), txt_bytes, cudaMemcpyHostToDevice);

    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);

    /* Step 0 (includes txt_mode_blocks 5L + cuBLASLt heuristic warmup) */
    rc = fdit_flux3_forward(eng, dx, lat_h, lat_w, timestep, next_sigma, dtxt, txt_len, 0, dout, stream);
    if (rc != 0) {
        fprintf(stderr, "fdit_flux3_forward step 0 failed: rc=%d\n", rc);
        fdit_flux3_destroy(eng);
        return 1;
    }
    fdit_flux3_get_stats(eng, &st);
    printf("[STEP 0] %.2f ms (txt_early=%.2f ms) | scratch=%.1f MiB\n",
           st.forward_ms, st.preprocess_txt_ms,
           static_cast<double>(st.scratch_vram_bytes) / (1024.0 * 1024.0));

    if (!href.empty()) {
        std::vector<__nv_bfloat16> hgot(x_bytes / 2);
        std::vector<__nv_bfloat16> hrf(x_bytes / 2);
        cudaMemcpy(hgot.data(), dout, x_bytes, cudaMemcpyDeviceToHost);
        memcpy(hrf.data(), href.data(), x_bytes);
        double dot = 0, na = 0, nb = 0, nd = 0, max_abs = 0;
        for (size_t i = 0; i < hgot.size(); ++i) {
            double a = __bfloat162float(hrf[i]);
            double b = __bfloat162float(hgot[i]);
            double d = a - b;
            dot += a * b; na += a * a; nb += b * b; nd += d * d;
            if (fabs(d) > max_abs) max_abs = fabs(d);
        }
        double cos = dot / sqrt(fmax(na * nb, 1e-30));
        double rel = sqrt(nd) / sqrt(fmax(na, 1e-30));
        double rmse = sqrt(nd / static_cast<double>(hgot.size()));
        printf("[PARITY vs PyTorch FLUX.%d] cosine=%.6f | rel_frob=%.6f | rmse=%.6f | max_abs=%.6f\n",
               st.arch, cos, rel, rmse, max_abs);
    }

    /* Timed steady-state steps (reusing cached txt_states!) */
    double sum_ms = 0.0;
    for (int s = 1; s < steps; ++s) {
        rc = fdit_flux3_forward(eng, dx, lat_h, lat_w, timestep, next_sigma, nullptr, txt_len, 1, dout, stream);
        if (rc != 0) { fprintf(stderr, "step %d failed rc=%d\n", s, rc); return 1; }
        fdit_flux3_get_stats(eng, &st);
        printf("[STEP %d] %.2f ms\n", s, st.forward_ms);
        sum_ms += st.forward_ms;
    }
    if (steps > 1) {
        printf("[STEADY] %.2f ms/step (avg of %d steps, ZERO Python/PyTorch!)\n", sum_ms / (steps - 1), steps - 1);
    }

    size_t free1 = 0, total1 = 0;
    cudaMemGetInfo(&free1, &total1);
    printf("[VRAM] used=%.1f MiB / total=%.1f MiB (delta=%.1f MiB vs start)\n",
           static_cast<double>(total1 - free1) / (1024.0 * 1024.0),
           static_cast<double>(total1) / (1024.0 * 1024.0),
           static_cast<double>(free0 - free1) / (1024.0 * 1024.0));

    cudaStreamDestroy(stream);
    cudaFree(dx); cudaFree(dtxt); cudaFree(dout);
    fdit_flux3_destroy(eng);
    return 0;
}
