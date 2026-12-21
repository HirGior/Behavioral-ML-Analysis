"""Run with python -m src.experiment in a foreground Windows console."""

import sys

from .console import (BACKSPACE, CTRL_ALT, ENTER, MODIFIERS, SHIFT, Console,
                      ConsoleError, Key, verify_releases)
from .features import PHRASE, measure
from .storage import REPETITIONS, Session


class Attempt:
    """Track positions in the public phrase and pair releases by virtual key."""

    def __init__(self):
        self.active: dict[int, int] = {}
        self.downs: list[int] = []
        self.ups: dict[int, int] = {}
        self.invalid = False
        self.enter_down = False
        self.enter_up = False
        self.deadline = None

    def feed(self, key: Key) -> bool:
        """Return True when the attempt has ended (including rejected attempts)."""
        if key.vk in MODIFIERS:
            return False
        if key.down:
            if key.vk == ENTER and not self.enter_down:
                self.enter_down = True
                self.deadline = key.ns + 4_000_000_000
            i = len(self.downs)
            if key.repeat != 1 or key.vk in self.active or key.flags & CTRL_ALT:
                self.invalid = True
            if key.vk == ENTER:
                if i != len(PHRASE):
                    self.invalid = True
            elif (i >= len(PHRASE) or key.char != PHRASE[i]
                  or key.vk in (BACKSPACE, 0, 0xE7)
                  or (key.char == "R" and not key.flags & SHIFT)):
                self.invalid = True
            if not self.invalid:
                self.active[key.vk] = i
                self.downs.append(key.ns)
        else:
            if key.vk == ENTER and self.enter_down:
                self.enter_up = True
            i = self.active.pop(key.vk, None)
            if i is not None:
                self.ups[i] = key.ns
        return self.enter_up and (self.invalid or not self.active)

    def result(self):
        if self.invalid or not self.enter_up or self.active:
            raise ValueError("Попытка неполная или отклонена.")
        return measure([(down, self.ups[i]) for i, down in enumerate(self.downs)])


def collect(session, read_key, prepare_attempt):
    print(f"Участник {session.subject}, сеанс {session.index}. Esc завершает сеанс.")
    while session.count < REPETITIONS:
        prepare_attempt()
        rep = session.count + 1
        print(f"[{rep}/{REPETITIONS}] Введите {PHRASE} и нажмите Enter.", flush=True)
        attempt = Attempt()
        while not attempt.feed(read_key(attempt.deadline)):
            pass
        if attempt.invalid:
            print("Попытка отклонена. Повторите строку целиком.")
            continue
        result = attempt.result()
        session.save(rep, result.seconds)
        print(f"Сохранено. {result.duration:.3f} с, {result.keys_per_second:.2f} клавиш/с.")
    print("Сеанс завершён.")


def main():
    try:
        console = Console()
        number = input("Номер участника (1–5): ").strip()
        if number not in {"1", "2", "3", "4", "5"}:
            raise ValueError("Введите один номер от 1 до 5.")
        with console.capture():
            verify_releases(console.next_key)
            session = Session(int(number))
            collect(session, console.next_key, console.prepare_attempt)
    except (KeyboardInterrupt, EOFError):
        print("\nСбор остановлен. Завершённые попытки сохранены.")
        return 0
    except (ConsoleError, OSError, ValueError) as error:
        print(f"Сбор остановлен. {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
