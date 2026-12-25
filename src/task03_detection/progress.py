"""只读查看正式训练进度，无 GPU 初始化。"""
import json
from pathlib import Path

def main():
    root = Path(__file__).resolve().parents[2]
    for key in ['B0', 'B1', 'A1', 'R1']:
        path = root / 'results/task03_detection/formal' / key / 'status.json'
        if not path.exists():
            print(f'{key}: queued')
            continue
        state = json.loads(path.read_text(encoding='utf-8'))
        print(f"{key}: {state['status']}, epoch={state.get('last_completed_epoch', 0)}/100, "
              f"best_epoch={state.get('best_epoch', '-')}, error={state.get('error', '-')}")
    final = root / 'results/task03_detection/FINAL_RESULTS.md'
    print(f'Final report ready: {final.exists()}')

if __name__ == '__main__':
    main()
