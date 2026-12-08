import { useEffect } from 'react';
import { JobRecord } from '../types';

interface JobQueueDrawerProps {
  open: boolean;
  onClose: () => void;
  jobs: JobRecord[];
  onCancel: (id: string) => void;
  onOpen: (job: JobRecord) => void;
}

const STATUS_LABEL: Record<JobRecord['status'], string> = {
  queued: 'Queued',
  running: 'Running',
  completed: 'Completed',
  failed: 'Failed',
  cancelled: 'Cancelled',
};

export function JobQueueDrawer({ open, onClose, jobs, onCancel, onOpen }: JobQueueDrawerProps) {
  // Escape closes the slide-over.
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  if (!open) return null;

  const active = jobs.filter((j) => j.status === 'queued' || j.status === 'running');
  const recent = jobs.filter((j) => j.status !== 'queued' && j.status !== 'running');

  return (
    <>
      <div className="drawer-backdrop" onMouseDown={onClose} />
      <aside className="queue-drawer" role="dialog" aria-modal="true" aria-label="Job Queue">
        <div className="modal-head">
          <span className="modal-title">Job Queue</span>
          <button type="button" className="icon-close" onClick={onClose} aria-label="Close">
            ×
          </button>
        </div>

        <div className="queue-body">
          {jobs.length === 0 && (
            <p className="queue-empty">No jobs yet — Generate, Edit, Inpaint, or Upscale to queue work.</p>
          )}

          {active.length > 0 && (
            <section className="queue-section">
              <span className="rail-title">Active</span>
              {active.map((job) => (
                <div key={job.id} className="job-row">
                  <div className="job-head">
                    <span className={`job-status is-${job.status}`}>{STATUS_LABEL[job.status]}</span>
                    <span className="job-kind mono-num">{job.kind}</span>
                  </div>
                  {job.progress && job.progress.total_steps > 0 && (
                    <div className="job-progress" aria-label="Step progress">
                      <div
                        className="job-progress-fill"
                        style={{
                          width: `${Math.min(100, (job.progress.step / job.progress.total_steps) * 100).toFixed(1)}%`,
                        }}
                      />
                    </div>
                  )}
                  {job.progress && (
                    <div className="job-meta mono-num">
                      Step {job.progress.step}/{job.progress.total_steps} · {job.progress.stage}
                    </div>
                  )}
                  <button type="button" className="btn-rail-ghost" onClick={() => onCancel(job.id)}>
                    Cancel
                  </button>
                </div>
              ))}
            </section>
          )}

          {recent.length > 0 && (
            <section className="queue-section">
              <span className="rail-title">Recent</span>
              {recent.slice(0, 12).map((job) => (
                <div key={job.id} className="job-row">
                  <div className="job-head">
                    <span className={`job-status is-${job.status}`}>{STATUS_LABEL[job.status]}</span>
                    <span className="job-kind mono-num">{job.kind}</span>
                  </div>
                  {job.error && <div className="job-error">{job.error}</div>}
                  {job.status === 'completed' && (
                    <button type="button" className="btn-rail-accent" onClick={() => onOpen(job)}>
                      Open in Darkroom
                    </button>
                  )}
                </div>
              ))}
            </section>
          )}
        </div>
      </aside>
    </>
  );
}
