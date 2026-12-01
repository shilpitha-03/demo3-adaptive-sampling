# Run a command inside WSL while keeping Windows from idle-sleeping (sleep/resume breaks CUDA in WSL).
# Does not change power settings; the request ends with this script. Closing the lid still sleeps.
# Usage (PowerShell):  .\run_awake.ps1 "bash scripts/train_expert.sh mw-assembly 1000000"
param([Parameter(Mandatory = $true)][string]$Command)

Add-Type -Namespace Win32 -Name Power -MemberDefinition @'
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
'@
$ES_CONTINUOUS = [uint32]"0x80000000"; $ES_SYSTEM_REQUIRED = [uint32]"0x00000001"
[void][Win32.Power]::SetThreadExecutionState($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED)
try {
    # Run from this folder (wsl-pipeline/), wherever the repo is checked out on Windows.
    $here = (wsl -d Ubuntu-22.04 -u root -- wslpath -a ($PSScriptRoot -replace '\\', '/')).Trim()
    wsl -d Ubuntu-22.04 -u root -- bash -lc "cd '$here' && $Command"
} finally {
    [void][Win32.Power]::SetThreadExecutionState($ES_CONTINUOUS)
}
