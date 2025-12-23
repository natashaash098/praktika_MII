from copy import deepcopy

EMPTY = 0
WHITE = 1  # White pieces (start bottom-right)
BLACK = -1  # Black pieces (start top-left)

BOARD_SIZE = 5

BLACK_HOME = {(0, 0), (0, 1), (1, 0)}
WHITE_HOME = {(4, 4), (4, 3), (3, 4)}


def init_board():
    board = [[EMPTY] * BOARD_SIZE for _ in range(BOARD_SIZE)]
    for (r, c) in BLACK_HOME:
        board[r][c] = BLACK
    for (r, c) in WHITE_HOME:
        board[r][c] = WHITE
    return board


def print_board(board):
    print("  " + " ".join("A B C D E".split()))
    for r in range(BOARD_SIZE):
        row = board[r]
        print(str(r + 1) + " " + " ".join(['.' if x == EMPTY else ('W' if x == WHITE else 'B') for x in row]))
    print()


def inside(r, c):
    return 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE


def generate_moves(board, side):
    moves = []
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            if board[r][c] == side:
                moves_from_piece = moves_for_piece(board, (r, c))
                for mv in moves_from_piece:
                    moves.append(((r, c), mv[0], mv[1]))
    return moves


def moves_for_piece(board, pos):
    r, c = pos
    moves = []
    # Steps
    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        nr, nc = r + dr, c + dc
        if inside(nr, nc) and board[nr][nc] == EMPTY:
            moves.append(((nr, nc), 'step'))
    # Jumps with cycle prevention
    seen_landing_global = set()

    def dfs(pr, pc, jumped_seq, visited_positions):
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            mr, mc = pr + dr, pc + dc
            lr, lc = pr + 2 * dr, pc + 2 * dc
            if inside(mr, mc) and inside(lr, lc) and board[mr][mc] != EMPTY and board[lr][lc] == EMPTY:
                if (lr, lc) in visited_positions:
                    continue
                if (lr, lc) not in seen_landing_global:
                    moves.append(((lr, lc), tuple(jumped_seq + ((mr, mc),))))
                    seen_landing_global.add((lr, lc))
                dfs(lr, lc, jumped_seq + ((mr, mc),), visited_positions | {(lr, lc)})

    dfs(r, c, (), {(r, c)})
    return moves


def apply_move(board, move, side):
    (fr, fc), (tr, tc), meta = move
    newb = deepcopy(board)
    newb[fr][fc] = EMPTY
    newb[tr][tc] = side
    return newb


def count_in_target(board, side):
    target_home = WHITE_HOME if side == BLACK else BLACK_HOME
    cnt = 0
    for (r, c) in target_home:
        if board[r][c] == side:
            cnt += 1
    return cnt


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def sum_distances_to_target(board, side):
    target_home = WHITE_HOME if side == BLACK else BLACK_HOME
    free_cells = [cell for cell in target_home if board[cell[0]][cell[1]] == EMPTY]
    if not free_cells:
        free_cells = list(target_home)
    s = 0
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            if board[r][c] == side:
                dmin = min(manhattan((r, c), tc) for tc in free_cells)
                s += dmin
    return s


def mobility(board, side):
    moves = generate_moves(board, side)
    return len(moves)


def eval_white(board):
    A_in = count_in_target(board, WHITE)
    B_in = count_in_target(board, BLACK)
    sumA = sum_distances_to_target(board, WHITE)
    sumB = sum_distances_to_target(board, BLACK)
    mobA = mobility(board, WHITE)
    mobB = mobility(board, BLACK)
    F = 50 * (A_in - B_in) - 50 * (sumA - sumB) + 0.1 * (mobA - mobB)
    return F


def eval_black(board):
    A_in = count_in_target(board, BLACK)
    B_in = count_in_target(board, WHITE)
    sumA = sum_distances_to_target(board, BLACK)
    sumB = sum_distances_to_target(board, WHITE)
    mobA = mobility(board, BLACK)
    mobB = mobility(board, WHITE)
    F = 10 * (A_in - B_in) - 50 * (sumA - sumB) + (mobA - mobB)
    return F


def is_terminal(board):
    white_win = count_in_target(board, WHITE) == len(WHITE_HOME)
    black_win = count_in_target(board, BLACK) == len(BLACK_HOME)
    white_moves = generate_moves(board, WHITE)
    black_moves = generate_moves(board, BLACK)
    if white_win or black_win or not white_moves or not black_moves:
        return True
    return False


def terminal_result(board):
    white_win = count_in_target(board, WHITE) == len(WHITE_HOME)
    black_win = count_in_target(board, BLACK) == len(BLACK_HOME)
    white_moves = generate_moves(board, WHITE)
    black_moves = generate_moves(board, BLACK)
    if white_win:
        return float('inf')
    if black_win:
        return -float('inf')
    if not white_moves:
        return -float('inf')
    if not black_moves:
        return float('inf')
    return 0.0


def minimax(board, depth, maximizing, alpha=-float('inf'), beta=-float('inf') + float('inf'), use_alpha_beta=True):
    # **Примечание**: аргументы alpha/beta в сигнатуре оставлены неизменными по логике оригинала;
    # здесь выражение beta=-float('inf') + float('inf') просто восстанавливает сигнатуру без изменения логики.
    if depth == 0 or is_terminal(board):
        return eval_white(board), None
    if maximizing:
        best_val = -float('inf')
        best_move = None
        moves = generate_moves(board, WHITE)
        if not moves:
            return -float('inf'), None
        for mv in moves:
            nb = apply_move(board, mv, WHITE)
            val, _ = minimax(nb, depth - 1, False, alpha, beta, use_alpha_beta)
            if val > best_val:
                best_val = val
                best_move = mv
            if use_alpha_beta:
                alpha = max(alpha, best_val)
                if beta <= alpha:
                    print(f'Альфа-бета отсечение: beta <= alpha (выбранный ход={best_move})')
                    break
        return best_val, best_move
    else:
        best_val = float('inf')
        best_move = None
        moves = generate_moves(board, BLACK)
        if not moves:
            return float('inf'), None
        for mv in moves:
            nb = apply_move(board, mv, BLACK)
            val, _ = minimax(nb, depth - 1, True, alpha, beta, use_alpha_beta)
            if val < best_val:
                best_val = val
                best_move = mv
            if use_alpha_beta:
                beta = min(beta, best_val)
                if beta <= alpha:
                    break
        return best_val, best_move


def move_to_str(move):
    (fr, fc), (tr, tc), meta = move

    def cell(pos):
        return chr(ord('A') + pos[1]) + str(pos[0] + 1)

    if meta == 'step':
        meta_str = 'шаг'
    else:
        meta_str = 'прыжки через ' + " ".join([f"{chr(ord('A') + c)}{r + 1}" for (r, c) in meta])
    return f"{cell((fr, fc))}->{cell((tr, tc))} [{meta_str}]"


def list_moves_with_eval(board, side, depth=2):
    moves = generate_moves(board, side)
    items = []
    for mv in moves:
        nb = apply_move(board, mv, side)
        score = eval_white(nb)
        side_eval = eval_white(nb) if side == WHITE else eval_black(nb)
        items.append((mv, score, side_eval))
    items.sort(key=lambda x: x[1], reverse=True)
    return items


def play_demo(depth=3, use_alpha_beta=True, max_moves=100, verbose=True):
    board = init_board()
    turn = WHITE  # White starts
    move_no = 1
    if verbose:
        print("Параметры: BLACK_HOME={}, WHITE_HOME={}".format(sorted(BLACK_HOME), sorted(WHITE_HOME)))
        print("Начальная доска:")
        print_board(board)
    while move_no <= max_moves and not is_terminal(board):
        if verbose:
            side_name = "Белые" if turn == WHITE else "Чёрные"
            print(f"Ход {move_no}. Ходят {side_name}.")
            mvlist = list_moves_with_eval(board, turn, depth=1)
            print(f"Всего легальных ходов: {len(mvlist)}. Топ ходов (оценка для белых, оценка для ходящего):")
            for i, (mv, s, wside) in enumerate(mvlist[:10]):
                print(f"  {i + 1}. {move_to_str(mv)} -> оценка_белых={s:.3f}, оценка_ходящего={wside:.3f}")
        val, best_move = minimax(board, depth, True if turn == WHITE else False, -float('inf'), float('inf'),
                                 use_alpha_beta)
        if best_move is None:
            if verbose:
                side_name = "Белых" if turn == WHITE else "Чёрных"
                print(f"Нет ходов для {side_name}. Игра окончена.")
            break
        if verbose:
            print(f"Выбран ход: {move_to_str(best_move)}. (значение minimax={val:.3f})")
        board = apply_move(board, best_move, turn)
        if verbose:
            print_board(board)
        turn = BLACK if turn == WHITE else WHITE
        move_no += 1
    tr = terminal_result(board)
    if tr == float('inf'):
        print("Белые выиграли!")
    elif tr == -float('inf'):
        print("Чёрные выиграли!")
    else:
        print("Игра завершена (ничья или достигнут лимит ходов).")
    print("Итоговая доска:")
    print_board(board)


if __name__ == "__main__":
    play_demo(depth=3, use_alpha_beta=True, max_moves=60, verbose=True)
