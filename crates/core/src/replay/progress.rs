// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use indicatif::{ProgressBar, ProgressStyle};
use std::collections::VecDeque;
use std::time::{Duration, Instant};

pub(super) struct ReplayProgress {
    bar: ProgressBar,
    log: Option<ProgressLog>,
}

struct ProgressLog {
    started: Instant,
    last_log: Instant,
    interval: Duration,
    total: usize,
    label: &'static str,
    samples: VecDeque<(Instant, u64)>,
}

impl ProgressLog {
    fn emit(&self, state: &str, completed: u64, eta: &str) {
        let elapsed = self.started.elapsed().as_secs_f64();
        eprintln!(
            "[replay progress] {}: {state}, completed={completed}/{}, elapsed={elapsed:.1}s, eta={eta}",
            self.label, self.total
        );
    }
}

impl ProgressLog {
    fn record(&mut self, now: Instant, completed: u64) {
        let window = Duration::from_secs(300);
        while self
            .samples
            .front()
            .is_some_and(|&(at, _)| now.duration_since(at) > window)
        {
            self.samples.pop_front();
        }
        let eta = self.samples.front().and_then(|&(at, count)| {
            let elapsed = now.duration_since(at);
            let advanced = completed.saturating_sub(count);
            let min_window = self
                .interval
                .saturating_mul(4)
                .min(Duration::from_secs(120));
            if advanced == 0 || elapsed < min_window {
                return None;
            }
            let remaining = (self.total as u64).saturating_sub(completed);
            Some(format!(
                "{:.0}s",
                remaining as f64 * elapsed.as_secs_f64() / advanced as f64
            ))
        });
        self.emit(
            "running",
            completed,
            eta.as_deref().unwrap_or("unavailable"),
        );
        self.samples.push_back((now, completed));
        self.last_log = now;
    }
}

impl ReplayProgress {
    pub(super) fn new(total_requests: usize, label: &'static str) -> Self {
        let bar = ProgressBar::new(total_requests as u64);
        bar.set_style(
            ProgressStyle::with_template(
                "[{elapsed_precise}] [{wide_bar:.cyan/blue}] {pos}/{len} ({eta}) {msg}",
            )
            .expect("progress bar template must be valid")
            .progress_chars("#>-"),
        );
        bar.set_message(label);
        let log = std::env::var("AISIM_REPLAY_PROGRESS_SECONDS")
            .ok()
            .and_then(|value| value.parse::<u64>().ok())
            .filter(|&seconds| seconds > 0)
            .map(|seconds| {
                let started = Instant::now();
                let log = ProgressLog {
                    started,
                    last_log: started,
                    interval: Duration::from_secs(seconds),
                    total: total_requests,
                    label,
                    samples: VecDeque::from([(started, 0)]),
                };
                log.emit("started", 0, "unavailable");
                log
            });
        Self { bar, log }
    }

    pub(super) fn inc_completed(&self) {
        self.bar.inc(1);
    }

    pub(super) fn tick(&mut self) {
        if let Some(log) = &mut self.log
            && log.last_log.elapsed() >= log.interval
        {
            log.record(Instant::now(), self.bar.position());
        }
    }

    pub(super) fn finish(&mut self) {
        if let Some(log) = self.log.take() {
            log.emit("replay finished", self.bar.position(), "0s");
        }
        self.bar.finish_and_clear();
    }
}

impl Drop for ReplayProgress {
    fn drop(&mut self) {
        if !self.bar.is_finished() {
            self.bar.finish_and_clear();
        }
    }
}
