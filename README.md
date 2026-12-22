# Replay-ML

Windows inference for osu!standard using a three-layer GRU and a cursor trajectory planner.
The release includes the trained model at `work/gru-large-impact.pt`.
The planner and the checkpoint are intended to be used together.

> [!WARNING]
> **Please do not use Replay-ML on Bancho or any other server that prohibits gameplay automation.**
>
> Replay-ML controls the cursor and presses keys for you in osu!lazer. This violates the
> [official osu! rules](https://osu.ppy.sh/wiki/en/Rules). Depending on the server,
> you could face **account restriction**.
>
> Please keep your sessions offline or use a server that explicitly allows automation.

## Setup

Use Python 3.11 on Windows. Run these commands in PowerShell from the repository root.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
```

Start [tosu](https://github.com/tosuapp/tosu) separately. The default local endpoint is
`http://127.0.0.1:24050/json/v2`. Set screen scaling to Off in osu!lazer.
The live runner supports standard mode with NoMod or No Fail and uses Z/X.

## Run

```powershell
.\run-impact.cmd
```

Control starts disabled. F8 toggles cursor and key input while the game is focused.
F9 releases the keys and exits. Run `.\run-impact.cmd --help` for command-line options.

## Verify

```powershell
.\.venv\Scripts\python.exe -m pytest -q -k "not test_training"
Get-FileHash .\work\gru-large-impact.pt -Algorithm SHA256
```

The checkpoint SHA-256 is `1B5CD8702195E0F7D793EF27047DE81B5702355D345B3F0E40C2E45125585F83`.
This checkout excludes personal replays, maps, training datasets, intermediate checkpoints
and local tosu files. No GPU is required for inference.
