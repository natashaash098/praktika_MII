from copy import deepcopy
import os
from PIL import Image, ImageDraw, ImageFont

EMPTY = 0
WHITE = 1  # белые (старт внизу-справа)
BLACK = -1  # чёрные (старт вверху-слева)

BOARD_SIZE = 5

# Дома (как в твоём примере)
BLACK_HOME = {(0, 0), (0, 1), (1, 0)}
WHITE_HOME = {(4, 4), (4, 3), (3, 4)}

# Параметры для генерации изображений
IMG_DIR = "imgs"
CELL_SIZE = 100  # пикселей на клетку
BOARD_PADDING = 40  # пространство для меток по краям
LIGHT_COLOR = "#F0D9B5"
DARK_COLOR = "#B58863"
LABEL_COLOR = "black"
PIECE_COLOR_WHITE = "white"
PIECE_COLOR_BLACK = "black"
PIECE_TEXT_COLOR_WHITE = "black"
PIECE_TEXT_COLOR_BLACK = "white"


# Попытка загрузить приличный шрифт, иначе дефолтный
def _get_font(size):
    return ImageFont.load_default()


FONT_LABEL = _get_font(18)
FONT_PIECE = _get_font(40)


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
    # Шаги
    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        nr, nc = r + dr, c + dc
        if inside(nr, nc) and board[nr][nc] == EMPTY:
            moves.append(((nr, nc), 'step'))
    # Прыжки с предотвращением циклов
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


# Новая версия minimax/alpha-beta:
# - eval_fn — фиксированная функция оценки, соответствующая игроку, который инициировал поиск.
# - eval_owner — сторона (WHITE или BLACK), чья функция оценки используется (тот, кто "поиск инициировал").
# - current_side — сторона, которая ходит в текущем узле.
# Интерпретация:
# - Если current_side == eval_owner -> в этом узле мы "максимизируем" eval_fn.
# - Иначе -> узел противника, он будет "минимизировать" eval_fn.
def minimax_ab(board, depth, current_side, eval_owner, eval_fn, alpha=-float('inf'), beta=float('inf'),
               use_alpha_beta=True):
    # Возвращает (value, best_move) где value — скалярная оценка eval_fn(board) для терминала/глубины
    if depth == 0 or is_terminal(board):
        return eval_fn(board), None

    moves = generate_moves(board, current_side)
    if not moves:
        # Нет ходов — оцениваем текущую позицию
        return eval_fn(board), None

    # Определяем, максимизируем или минимизируем
    maximizing = (current_side == eval_owner)

    best_move = None
    if maximizing:
        value = -float('inf')
        for mv in moves:
            nb = apply_move(board, mv, current_side)
            val_child, _ = minimax_ab(nb, depth - 1, BLACK if current_side == WHITE else WHITE, eval_owner, eval_fn,
                                      alpha, beta, use_alpha_beta)
            if val_child > value:
                value = val_child
                best_move = mv
            if use_alpha_beta:
                alpha = max(alpha, value)
                if beta <= alpha:
                    # Отсечение
                    # печатаем информацию об отсечении (на русском)
                    print(f"Альфа-бета отсечение: beta <= alpha (выбранный ход={move_to_str(best_move)}, BETA = {beta}, ALPHA = {alpha})")
                    break
        return value, best_move
    else:
        value = float('inf')
        for mv in moves:
            nb = apply_move(board, mv, current_side)
            val_child, _ = minimax_ab(nb, depth - 1, BLACK if current_side == WHITE else WHITE, eval_owner, eval_fn,
                                      alpha, beta, use_alpha_beta)
            if val_child < value:
                value = val_child
                best_move = mv
            if use_alpha_beta:
                beta = min(beta, value)
                if beta <= alpha:
                    # Отсечение (минимизирующая сторона использует те же границы, но на практике отсечение может быть реже)
                    break
        return value, best_move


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


# --- Функции для генерации изображений через Pillow ---
def ensure_img_dir():
    os.makedirs(IMG_DIR, exist_ok=True)


def _text_size(draw, text, font):
    bbox = draw.textbbox((0, 0), text, font=font)
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    return w, h

def draw_and_save_board(board, move_no):
    ensure_img_dir()
    size = BOARD_SIZE * CELL_SIZE + BOARD_PADDING * 2
    img = Image.new("RGB", (size, size), "white")
    draw = ImageDraw.Draw(img)

    # Верхний и левый отступ для меток
    offset_x = BOARD_PADDING
    offset_y = BOARD_PADDING

    # Рисуем клетки
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            x0 = offset_x + c * CELL_SIZE
            y0 = offset_y + r * CELL_SIZE
            x1 = x0 + CELL_SIZE
            y1 = y0 + CELL_SIZE
            color = LIGHT_COLOR if (r + c) % 2 == 0 else DARK_COLOR
            draw.rectangle([x0, y0, x1, y1], fill=color)

    # Метки столбцов A..E
    for c in range(BOARD_SIZE):
        x = offset_x + c * CELL_SIZE + CELL_SIZE / 2
        y = offset_y - BOARD_PADDING / 2
        label = chr(ord('A') + c)
        w, h = _text_size(draw, label, FONT_LABEL)
        draw.text((x - w / 2, y - h / 2), label, fill=LABEL_COLOR, font=FONT_LABEL)

    # Метки строк 1..5 слева
    for r in range(BOARD_SIZE):
        x = offset_x - BOARD_PADDING / 2
        y = offset_y + r * CELL_SIZE + CELL_SIZE / 2
        label = str(r + 1)
        w, h = _text_size(draw, label, FONT_LABEL)
        draw.text((x - w / 2, y - h / 2), label, fill=LABEL_COLOR, font=FONT_LABEL)

    # Рисуем шашки (W / B)
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            piece = board[r][c]
            if piece != EMPTY:
                x = offset_x + c * CELL_SIZE + CELL_SIZE / 2
                y = offset_y + r * CELL_SIZE + CELL_SIZE / 2
                radius = int(CELL_SIZE * 0.35)
                if piece == WHITE:
                    # белая фигура: белый кружок с чёрной буквой W
                    draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=PIECE_COLOR_WHITE,
                                 outline="black")
                else:
                    # чёрная фигура: чёрный кружок с белой буквой B
                    draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=PIECE_COLOR_BLACK,
                                 outline="black")

    # Сохраняем
    path = os.path.join(IMG_DIR, f"{move_no}.png")
    img.save(path)


# --- Конечная демонстрация с записью изображений ---
def play_demo(depth=3, use_alpha_beta=True, max_moves=100, verbose=True):
    board = init_board()
    turn = WHITE  # белые начинают
    move_no = 0  # номер для изображения: 0 - начальная позиция
    if verbose:
        print("Параметры: BLACK_HOME={}, WHITE_HOME={}".format(sorted(BLACK_HOME), sorted(WHITE_HOME)))
        print("Начальная доска:")
        print_board(board)
    # Сохраняем начальную картинку
    draw_and_save_board(board, move_no)

    step = 0
    while step < max_moves and not is_terminal(board):
        if verbose:
            side_name = "Белые" if turn == WHITE else "Чёрные"
            print(f"Ход {step + 1}. Ходят {side_name}.")
            mvlist = list_moves_with_eval(board, turn, depth=1)
            print(f"Всего возможных ходов: {len(mvlist)}. Лучшие ходы (оценка для белых, оценка для ходящего):")
            for i, (mv, s, wside) in enumerate(mvlist[:10]):
                side_text = f'оценка белых: {s:.3f}' if turn==WHITE else f'оценка черных: {wside:.3f}'
                print(f"  {i + 1}. {move_to_str(mv)} -> {side_text}")

        # В зависимости от того, кто ходит, запускаем minimax с соответствующей функцией оценки.
        if turn == WHITE:
            eval_fn = eval_white
            eval_owner = WHITE
        else:
            eval_fn = eval_black
            eval_owner = BLACK

        val, best_move = minimax_ab(board, depth, turn, eval_owner, eval_fn, -float('inf'), float('inf'),
                                   use_alpha_beta)
        if best_move is None:
            if verbose:
                side_name = "Белых" if turn == WHITE else "Чёрных"
                print(f"Нет ходов для {side_name}. Игра окончена.")
            break
        if verbose:
            print(f"Выбран ход: {move_to_str(best_move)}")
        board = apply_move(board, best_move, turn)
        # увеличиваем номер изображения и сохраняем позицию после хода
        move_no += 1
        draw_and_save_board(board, move_no)
        if verbose:
            print_board(board)
        turn = BLACK if turn == WHITE else WHITE
        step += 1

    tr = terminal_result(board)
    if tr == float('inf'):
        print("Белые выиграли!")
    elif tr == -float('inf'):
        print("Чёрные выиграли!")
    else:
        print("Игра завершена (ничья или достигнут лимит ходов).")
    print("Итоговая доска:")
    print_board(board)
    print(f"Изображения сохранены в папке '{IMG_DIR}' (файлы от 0.png до {move_no}.png).")


if __name__ == "__main__":
    play_demo(depth=3, use_alpha_beta=True, max_moves=60, verbose=True)
