"""CLI validation tests require neither model weights nor a free accelerator."""
import subprocess
import sys

server, generate = sys.argv[1:]


def check(binary, *args, contains, ok=False):
    result = subprocess.run([binary, *args], text=True, capture_output=True, timeout=5)
    assert (result.returncode == 0) == ok, (result.returncode, args)
    assert contains in result.stderr + result.stdout, (args, result.stderr)


for executable in [server, generate]:
    check(executable, '--help', contains='--model', ok=True)
    check(executable, '--weight-residency', 'maybe', contains='auto, on or off')
    check(executable, '--devices', contains='missing value' if executable == server else 'missing argument')
check(server, '--host', '0.0.0.0', contains='--api-key-file')
check(server, '--port', '8080http', contains='invalid value')
check(server, '--idle-seconds', '0', contains='invalid port or TTL')
check(generate, '--actions', 'teleport', contains='invalid action')
check(generate, '--actions', 'stay,', contains='missing action')
check(generate, '--width', '385', contains='multiples of 32')
check(generate, '--seed', '4294967296', contains='invalid value')
check(generate, '--prompt', ' ', contains='nonempty scene')
check(generate, '--prompt', 'a lake', '--actions', ','.join(['stay']*144), contains='model horizon')
