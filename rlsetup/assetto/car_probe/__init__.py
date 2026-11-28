"""AC car probe: measures what the AC SF70H replica still needs (brake torque, engine power, camber / toe / rod / wing units) in the running game.

    python -m rlsetup.assetto.car_probe                  # offline plan
    python -m rlsetup.assetto.car_probe --execute ...    # drives (see --help and platforms/windows/ac/ac_car_probe.ps1)

Modules: config (guards), trace (telemetry columns), track (longest straight), control (run state machine), link (UDP, release, teleport), session (runs and
stationary blocks), setups (setup files, Documents path), fits / static_fits (the fits), replica (the same maneuvers on our AC backend), analysis, report, cli.
"""


def main(argv=None):
    from .cli import main as _main
    return _main(argv)
