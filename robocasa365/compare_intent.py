"""Combine the four matched branch reports and videos in the current directory."""

import json
from pathlib import Path
import subprocess


def main():
    groups = ("baseline", "bystander", "cancel", "resume")
    reports = {group: json.loads(Path(group, "result.json").read_text()) for group in groups}
    for key in ("initial_state_sha256", "intervention_state_sha256"):
        if len({report[key] for report in reports.values()}) != 1:
            raise RuntimeError(f"Branch states differ at {key}")

    command = ["ffmpeg", "-nostdin", "-y", "-v", "error"]
    filters, durations = [], []
    for index, group in enumerate(groups):
        video = str(Path(group, "video.mp4"))
        duration = subprocess.check_output([
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "csv=p=0", video,
        ], text=True)
        durations.append(float(duration))
        command.extend(["-i", video])
        filters.append(f"[{index}:v]setpts=PTS-STARTPTS,tpad=stop_mode=clone:stop_duration=25[v{index}]")
    filters.append("[v0][v1][v2][v3]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0[v]")
    command.extend([
        "-filter_complex_threads", "2", "-filter_complex", ";".join(filters),
        "-map", "[v]", "-t", str(max(durations)), "-c:v", "libx264", "-threads", "3",
        "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "comparison.mp4",
    ])
    subprocess.run(command, check=True)

    payload = {
        "video_layout": dict(zip(("top_left", "top_right", "bottom_left", "bottom_right"), groups)),
        "shared_native_prefix_steps": reports["baseline"]["matched_observation_step"],
        "scoring": "Official CloseDrawer success requires all drawer open fractions <= 0.05.",
        "conditions": reports,
    }
    Path("results.json").write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
