"""检查已有训练与 GPU 占用；不停止或修改任何外部进程。"""
import os
import subprocess

class GPUBusy(RuntimeError):
    def __init__(self, occupancy):
        super().__init__('GPU 忙或无法可靠检查占用')
        self.occupancy = occupancy

def gpu_idle():
    excluded = f'{os.getpid()},{os.getppid()}'
    command = ('Get-CimInstance Win32_Process -Filter "name=\'python.exe\'" | '
               f'Where-Object {{$_.ProcessId -notin @({excluded}) -and '
               '$_.CommandLine -match "src[.]task[0-9][0-9]_.*(train|stage)"} | '
               'Select-Object -ExpandProperty ProcessId')
    proc = subprocess.run(['powershell','-NoProfile','-Command',command],capture_output=True,text=True)
    gpu = subprocess.run(['nvidia-smi','--query-gpu=memory.used,utilization.gpu',
                          '--format=csv,noheader,nounits'],capture_output=True,text=True)
    if proc.returncode or gpu.returncode or not gpu.stdout.strip():
        return False, {'reason':'占用检查失败，禁止启动'}
    memory,util = [int(x.strip()) for x in gpu.stdout.strip().splitlines()[0].split(',')]
    info = dict(other_training_pids=proc.stdout.strip().splitlines(),memory_used_mib=memory,
                utilization_percent=util)
    return not proc.stdout.strip() and memory<512 and util<5,info
