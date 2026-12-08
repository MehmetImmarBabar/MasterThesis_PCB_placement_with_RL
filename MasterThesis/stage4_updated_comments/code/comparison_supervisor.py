"""Lightweight total deadline for the comparison worker, including imports."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def wait_for_worker(command, seconds, env=None):
    started = time.monotonic()
    process = subprocess.Popen(command, env=env)
    status = 'completed'
    try:
        process.wait(timeout=max(0.01, seconds))
        if process.returncode:
            status = 'failed'
    except subprocess.TimeoutExpired:
        status = 'time_limit'
        process.kill()
        process.wait()
    except KeyboardInterrupt:
        status = 'interrupted'
        if process.poll() is None:
            process.terminate()
            process.wait()
    return dict(status=status, exit_code=process.returncode,
                elapsed_seconds=time.monotonic()-started)


def supervise(script, default_output=None, default_minutes=30):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--max-minutes', type=float, default=default_minutes)
    parser.add_argument('--out-dir', type=Path, default=default_output or Path(script).parent/'outputs_learning_comparison')
    args, _ = parser.parse_known_args()
    if args.max_minutes <= 0:
        parser.error('--max-minutes must be positive')
    out = args.out_dir/datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    command = [sys.executable, '-u', str(script), *sys.argv[1:],
               '--comparison-worker', '--run-dir', str(out.resolve())]
    print(f'[comparison] Output: {out}\n[comparison] Total limit: {args.max_minutes:g} minutes; '
          'all stages included.', flush=True)
    result = wait_for_worker(command, args.max_minutes*60,
        dict(os.environ, PYTHONIOENCODING='utf-8', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1'))
    (out/'run_status.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    if result['status'] != 'completed':
        for name in ('comparison.json','ranking.json','trajectories.json','experiment.json','preparation.json'):
            path = out/name
            if path.exists():
                report = json.loads(path.read_text(encoding='utf-8'))
                report['status'] = result['status']
                partial = path.with_suffix('.partial.json')
                partial.write_text(json.dumps(report,indent=2),encoding='utf-8')
                partial.replace(path)
        markdown = out/'report.md'
        if markdown.exists():
            contents = markdown.read_text(encoding='utf-8')
            contents = contents.replace('Status: running', f"Status: {result['status']}")
            markdown.write_text(contents,encoding='utf-8')
        print('[comparison] Stopped; completed models and saved evaluations are preserved.',flush=True)
    print(f"[comparison] {result['status']}; results: {out}",flush=True)
    return 0 if result['status'] == 'completed' else 2
