"""Headless round-robin runner. Run with the Python environment containing pygame."""
import argparse
import ast
import csv
import importlib.util
import itertools
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np


def worker(path, connection):
    os.environ['SDL_VIDEODRIVER'] = 'dummy'
    os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = '1'
    try:
        spec = importlib.util.spec_from_file_location('contestant', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        connection.send(('ready', None))
        while True:
            request = connection.recv()
            if request is None:
                break
            state, color, seed = request
            np.random.seed(seed)
            before = tuple(x.copy() for x in state)
            start = time.perf_counter()
            try:
                move = module.best_move(state, color)
                elapsed = time.perf_counter() - start
                mutated = any(not np.array_equal(a, b) for a, b in zip(state, before))
                connection.send(('move', (move, elapsed, mutated)))
            except Exception as exc:
                connection.send(('error', repr(exc)))
    except Exception as exc:
        connection.send(('error', repr(exc)))
    finally:
        connection.close()


class Player:
    def __init__(self, path):
        self.connection, child = mp.Pipe()
        self.process = mp.Process(target=worker, args=(str(path), child))
        self.process.start()
        child.close()
        if not self.connection.poll(30):
            self.close()
            raise RuntimeError(f'{path.name}: import timed out')
        status, detail = self.connection.recv()
        if status != 'ready':
            self.close()
            raise RuntimeError(f'{path.name}: import failed: {detail}')

    def close(self):
        if self.process.is_alive():
            self.process.terminate()
        self.process.join()
        self.connection.close()


def winning_line(board, horizontal, vertical, row, col):
    color = board[row, col]
    rows, cols = board.shape
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        line = [(row, col)]
        for sign in (-1, 1):
            r, c = row, col
            while True:
                nr, nc = r + sign * dr, c + sign * dc
                if not (0 <= nr < rows and 0 <= nc < cols):
                    break
                connected = (horizontal[r, min(c, nc)] if dr == 0 else
                             vertical[min(r, nr), c] if dc == 0 else True)
                if not connected or board[nr, nc] != color:
                    break
                line.append((nr, nc))
                r, c = nr, nc
        if len(line) == 5:
            return line
    return []


def play(paths, black, white, seed, args):
    rng = np.random.RandomState(seed)
    board = np.zeros((args.rows, args.cols), dtype=int)
    horizontal = rng.random_sample((args.rows, args.cols - 1)) < args.horizontal
    vertical = rng.random_sample((args.rows - 1, args.cols)) < args.vertical
    result = dict(black=black, white=white, seed=seed, moves=[],
                  seconds={black: 0.0, white: 0.0}, winning_line=[])
    players = {}
    try:
        for name in (black, white):
            try:
                players[name] = Player(paths[name])
            except Exception as exc:
                result.update(winner=white if name == black else black,
                              reason='import_error', detail=str(exc))
                return result
        for turn in range(args.rows * args.cols):
            color = 1 if turn % 2 == 0 else -1
            name = black if color == 1 else white
            opponent = white if color == 1 else black
            player = players[name]
            player.connection.send(((board.copy(), horizontal.copy(), vertical.copy()),
                                    color, (seed * 1009 + turn) % (2**32)))
            if not player.connection.poll(args.hard_timeout):
                result['seconds'][name] += args.hard_timeout
                result.update(winner=opponent, reason='hard_timeout', detail=name)
                return result
            try:
                status, payload = player.connection.recv()
            except (EOFError, OSError):
                status, payload = 'error', 'worker exited'
            if status != 'move':
                result.update(winner=opponent, reason='runtime_error', detail=str(payload))
                return result
            move, elapsed, mutated = payload
            result['seconds'][name] += elapsed
            entry = dict(player=name, color=color, seconds=elapsed,
                         over_five_seconds=elapsed > 5, input_modified=mutated)
            result['moves'].append(entry)
            try:
                r, c = move
                if (isinstance(r, (bool, np.bool_)) or isinstance(c, (bool, np.bool_))
                    or not isinstance(r, (int, np.integer))
                    or not isinstance(c, (int, np.integer))):
                    raise ValueError('coordinates must be integers')
                r, c = int(r), int(c)
                if not (0 <= r < args.rows and 0 <= c < args.cols) or board[r, c]:
                    raise ValueError('out of bounds or occupied')
            except Exception as exc:
                entry['returned_move'] = repr(move)
                result.update(winner=opponent, reason='illegal_move', detail=str(exc))
                return result
            entry['position'] = [r, c]
            board[r, c] = color
            line = winning_line(board, horizontal, vertical, r, c)
            if line:
                result.update(winner=name, reason='exact_five', winning_line=line)
                return result
        result.update(winner=white, reason='full_board_white_win')
        return result
    finally:
        for player in players.values():
            player.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base = Path(__file__).resolve().parent
    parser.add_argument('--projects', type=Path, default=base / 'project')
    parser.add_argument('--output', type=Path, default=base / 'results')
    parser.add_argument('--matches', type=int, default=10)
    parser.add_argument('--seed', type=int, default=5002)
    parser.add_argument('--hard-timeout', type=float, default=30,
                        help='Harness policy: forfeit when a call exceeds this many seconds')
    parser.add_argument('--rows', type=int, default=17)
    parser.add_argument('--cols', type=int, default=13)
    parser.add_argument('--horizontal', type=float, default=.85)
    parser.add_argument('--vertical', type=float, default=.7)
    args = parser.parse_args()
    paths = {}
    for path in sorted(args.projects.glob('*.py')):
        tree = ast.parse(path.read_text(encoding='utf-8-sig'))
        if any(isinstance(n, ast.FunctionDef) and n.name == 'best_move' for n in tree.body):
            paths[path.stem] = path.resolve()
    if not 2 <= len(paths) <= 4:
        parser.error(f'Expected 2–4 .py projects defining best_move; found {len(paths)}')
    if args.matches < 1 or args.rows < 1 or args.cols < 1 or args.hard_timeout <= 0:
        parser.error('matches, dimensions and hard timeout must be positive')
    args.output = args.output / time.strftime('%Y%m%d-%H%M%S')
    args.output.mkdir(parents=True, exist_ok=False)
    stats = {name: dict(project=name, games=0, wins=0, black_wins=0, white_wins=0,
                       exact_five_wins=0, full_board_wins=0, abnormal_wins=0,
                       match_wins=0, time_tiebreak_wins=0, match_draws=0,
                       moves=0, total_seconds=0.0, over_five_seconds=0,
                       input_modifications=0) for name in paths}
    matches = []
    total = len(paths) * (len(paths) - 1) // 2 * args.matches
    with (args.output / 'games.jsonl').open('w', encoding='utf-8') as log:
        for a, b in itertools.combinations(paths, 2):
            for index in range(args.matches):
                games = []
                for leg, (black, white) in enumerate(((a, b), (b, a))):
                    seed = args.seed + index * 2 + leg
                    game = play(paths, black, white, seed, args)
                    game.update(match_index=index + 1, leg=leg + 1)
                    games.append(game)
                    log.write(json.dumps(game) + '\n')
                    log.flush()
                    for name in (a, b):
                        s = stats[name]
                        s['games'] += 1
                        s['total_seconds'] += game['seconds'][name]
                    for move in game['moves']:
                        s = stats[move['player']]
                        s['moves'] += 1
                        s['over_five_seconds'] += move['over_five_seconds']
                        s['input_modifications'] += move['input_modified']
                    s = stats[game['winner']]
                    s['wins'] += 1
                    s['black_wins' if game['winner'] == black else 'white_wins'] += 1
                    s[{'exact_five': 'exact_five_wins', 'full_board_white_win':
                       'full_board_wins'}.get(game['reason'], 'abnormal_wins')] += 1
                    print(f'{a} vs {b}, match {index+1}, leg {leg+1}: '
                          f'{game["winner"]} wins ({game["reason"]})', flush=True)
                seconds = {n: sum(g['seconds'][n] for g in games) for n in (a, b)}
                if games[0]['winner'] == games[1]['winner']:
                    winner, reason = games[0]['winner'], 'two_wins'
                elif seconds[a] != seconds[b]:
                    winner, reason = min(seconds, key=seconds.get), 'time_tiebreak'
                    stats[winner]['time_tiebreak_wins'] += 1
                else:
                    winner, reason = None, 'equal_time'
                    for n in (a, b):
                        stats[n]['match_draws'] += 1
                if winner:
                    stats[winner]['match_wins'] += 1
                matches.append(dict(a=a, b=b, index=index+1, winner=winner,
                                    reason=reason, seconds=seconds))
                print(f'[{len(matches)}/{total}] Match winner: {winner} ({reason})', flush=True)
                (args.output / 'matches.json').write_text(json.dumps(matches, indent=2))
    for s in stats.values():
        s['win_rate'] = s['wins'] / s['games']
        s['average_move_seconds'] = s['total_seconds'] / max(s['moves'], 1)
    ranking = sorted(stats.values(), key=lambda s: (-s['match_wins'], -s['wins']))
    with (args.output / 'summary.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(ranking[0]))
        writer.writeheader()
        writer.writerows(ranking)
    (args.output / 'config.json').write_text(json.dumps(dict(
        projects={k: str(v) for k, v in paths.items()},
        settings={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}), indent=2))
    for s in ranking:
        print(f'{s["project"]}: {s["match_wins"]} match wins, '
              f'{s["wins"]}/{s["games"]} game wins, '
              f'{s["average_move_seconds"]:.4f}s/move')
    print(f'Results: {args.output}')


if __name__ == '__main__':
    mp.freeze_support()
    main()
