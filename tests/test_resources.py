import subprocess
import sys

from assetwright.resources import take_turn

HOLD = "import sys; from assetwright.resources import take_turn; take_turn(print, {name!r}); print('mine', flush=True); sys.stdin.read()"


def test_a_second_process_waits_until_the_first_ends():
    name = "assetwright-test-turn"
    first = subprocess.Popen([sys.executable, "-c", HOLD.format(name=name)], text=True,
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        assert first.stdout.readline().strip() == "mine"
        said = []

        def say(text):
            said.append(text)
            first.stdin.close()  # the first process ends, without giving up its turn

        take_turn(say, name)
        assert said == ["waiting for another assetwright job to finish"]
        take_turn(said.append, name)  # a stage with two models asks twice
        assert len(said) == 1
    finally:
        first.kill()
        first.wait()
