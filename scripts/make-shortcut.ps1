# Builds the app and puts a "NeuronYard" shortcut on the Desktop.
# Usage: powershell -ExecutionPolicy Bypass -File scripts\make-shortcut.ps1
$root = Split-Path -Parent $PSScriptRoot
$electron = Join-Path $root 'node_modules\electron\dist\electron.exe'
if (-not (Test-Path $electron)) { throw "Electron isn't installed yet. Run: npm.cmd install" }

Push-Location $root
npm.cmd run build | Out-Null
Pop-Location

$lnk = Join-Path ([Environment]::GetFolderPath('Desktop')) 'NeuronYard.lnk'
$shell = New-Object -ComObject WScript.Shell
$s = $shell.CreateShortcut($lnk)
$s.TargetPath = $electron
$s.Arguments = "`"$root`""
$s.WorkingDirectory = $root
$s.IconLocation = (Join-Path $root 'build\icon.ico') + ',0'
$s.Description = 'NeuronYard: build, train and version your own AIs'
$s.Save()
Write-Output "Shortcut created: $lnk"
