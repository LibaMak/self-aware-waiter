"""Pygame top-down physical renderer for Self-Aware Waiter (1000x560).

Features:
  - 24x14 tile map (30px/tile = 720x420) with Kitchen Pickup, Service Bell,
    Trash Can (fill meter + FULL tag), Staff Rest Area (sofa + lamp + REST),
    4 tables with chairs, and entrance door queue.
  - Procedural animated human characters (waiter with apron, customers, helper)
    with walk cycle, carrying tray/garbage bag, wiping, Zzz resting, bell ringing,
    and tired walk when stamina < 0.3.
  - NO on-screen action buttons. Slim bottom hint bar with carrying icon & task text.
  - Top bar 44x44px speed control widget (- / Speed: 1x / +).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import pygame

from env.grid import (
    BELL_VISUAL_TILE,
    DOOR_TILE,
    GRID_H,
    GRID_W,
    KITCHEN_RECT_TILES,
    PICKUP_VISUAL_TILE,
    REST_AREA_RECT_TILES,
    REST_LAMP_TILE,
    REST_SEAT_TILE,
    TABLE_CENTERS,
    TABLE_FOOTPRINTS,
    TRASH_VISUAL_TILE,
)
from env.restaurant_env import Customer, DAY_SECONDS, RestaurantEnv, Table
from ui.settings import format_speed_label
from utils.paths import resource_path

# Window & layout geometry (1000 x 560)
WIN_W = 1000
WIN_H = 560
SCENE_W = 720
PANEL_W = 280
TILE_PX = 30                      # 24 * 30 = 720px wide, 14 * 30 = 420px tall
TOP_BAR_H = 56                    # Fits 44x44 speed buttons with 6px vertical margin
FLOOR_TOP = TOP_BAR_H
FLOOR_H = GRID_H * TILE_PX        # 420px (y: 56..476)
HINT_BAR_H = WIN_H - TOP_BAR_H - FLOOR_H  # 84px (y: 476..560)

# Color palette
BG_PANEL = (23, 30, 38)           # #171E26
BG_CARD = (31, 41, 51)            # #1F2933
BORDER_CARD = (52, 67, 82)
TOP_BAR_BG = (28, 37, 47)
HINT_BAR_BG = (25, 33, 42)

TEAL = (61, 214, 181)             # #3DD6B5
GREEN = (46, 204, 113)
AMBER = (245, 180, 84)            # #F5B454
RED = (255, 107, 107)             # #FF6B6B
TEXT_LIGHT = (236, 242, 248)
TEXT_MUTED = (148, 163, 184)
TEXT_DARK = (18, 24, 31)

WOOD_A = (196, 155, 110)
WOOD_B = (186, 145, 100)
WOOD_LINE = (162, 122, 80)
WALL_COLOR = (74, 58, 48)
WALL_TOP = (98, 78, 64)
COUNTER_TOP = (220, 226, 234)
COUNTER_EDGE = (118, 130, 144)
REST_RUG = (68, 92, 104)

SHIRT_COLORS = [
    (74, 144, 226),
    (230, 126, 34),
    (155, 89, 182),
    (26, 188, 156),
    (231, 76, 60),
    (218, 165, 32),
]
SKIN_COLORS = [
    (248, 218, 190),
    (232, 190, 152),
    (198, 148, 112),
    (150, 104, 74),
]
HAIR_COLORS = [
    (42, 32, 26),
    (102, 66, 38),
    (184, 138, 68),
    (28, 28, 34),
]


class RestaurantRenderer:
    """Renders the physical 24x14 restaurant, human characters, and right-hand AI panel."""

    def __init__(self, headless: bool = False) -> None:
        self.headless = headless
        if not pygame.get_init():
            pygame.init()
        if not pygame.font.get_init():
            pygame.font.init()

        self.screen = pygame.display.set_mode((WIN_W, WIN_H), 0)
        pygame.display.set_caption("Self-Aware Waiter")
        try:
            icon_p = resource_path("assets/icon.png")
            if icon_p.exists():
                pygame.display.set_icon(pygame.image.load(str(icon_p)))
        except Exception:
            pass
        self.clock = pygame.time.Clock()

        # Built-in pygame font (freesansbold) so no external/system fonts are required
        self.font_title = pygame.font.Font(None, 26)
        self.font_big = pygame.font.Font(None, 46)
        self.font_med_bold = pygame.font.Font(None, 20)
        self.font_med = pygame.font.Font(None, 19)
        self.font_small_bold = pygame.font.Font(None, 16)
        self.font_small = pygame.font.Font(None, 16)
        self.font_tiny = pygame.font.Font(None, 14)

        self._visual_time: float = 0.0

        # ONLY on-screen controls during gameplay: 44x44 speed widget (- / +) + End Run button
        self.speed_dec_rect = pygame.Rect(210, 6, 44, 44)
        self.speed_inc_rect = pygame.Rect(344, 6, 44, 44)
        self.end_run_rect = pygame.Rect(396, 6, 72, 44)

        # Menu screen buttons (4 centered buttons + clock-out toggle)
        self.menu_buttons: Dict[str, pygame.Rect] = {}
        mw, mh, mgap = 280, 44, 10
        mx = (WIN_W - mw) // 2
        my_start = 172
        for idx, key in enumerate(("play", "agent", "train", "toggle_clock_out", "quit")):
            self.menu_buttons[key] = pygame.Rect(mx, my_start + idx * (mh + mgap), mw, mh)

        # Overlay modal button rects
        self.quit_yes_rect = pygame.Rect(WIN_W // 2 - 155, WIN_H // 2 + 24, 140, 46)
        self.quit_no_rect = pygame.Rect(WIN_W // 2 + 15, WIN_H // 2 + 24, 150, 46)
        self.result_buttons: Dict[str, pygame.Rect] = {
            "play_again": pygame.Rect(WIN_W // 2 - 235, WIN_H - 70, 145, 46),
            "watch_agent": pygame.Rect(WIN_W // 2 - 72, WIN_H - 70, 145, 46),
            "main_menu": pygame.Rect(WIN_W // 2 + 90, WIN_H - 70, 145, 46),
        }

    @staticmethod
    def play_warning_beep() -> None:
        """Play a soft non-blocking warning tone if audio mixer is available."""
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=22050, size=-16, channels=1, buffer=512)
            sr = 22050
            dur = 0.12
            t = np.linspace(0.0, dur, int(sr * dur), endpoint=False)
            env_fade = np.linspace(1.0, 0.0, len(t))
            wave = (np.sin(2.0 * np.pi * 660.0 * t) * 3200 * env_fade).astype(np.int16)
            snd = pygame.sndarray.make_sound(wave)
            snd.play()
        except Exception:
            pass

    @staticmethod
    def tile_to_px(tx: float, ty: float) -> Tuple[int, int]:
        return int(tx * TILE_PX), int(FLOOR_TOP + ty * TILE_PX)

    @staticmethod
    def px_to_tile(px: int, py: int) -> Optional[Tuple[int, int]]:
        if 0 <= px < SCENE_W and FLOOR_TOP <= py < FLOOR_TOP + FLOOR_H:
            return px // TILE_PX, (py - FLOOR_TOP) // TILE_PX
        return None

    def hit_test_speed_button(self, pos: Tuple[int, int]) -> Optional[int]:
        """Return -1 or +1 if click hit the 44x44 speed - / + buttons."""
        if self.speed_dec_rect.collidepoint(pos):
            return -1
        if self.speed_inc_rect.collidepoint(pos):
            return 1
        return None

    def hit_test_end_run_button(self, pos: Tuple[int, int]) -> bool:
        return self.end_run_rect.collidepoint(pos)

    def hit_test_menu_button(self, pos: Tuple[int, int]) -> Optional[str]:
        for key, rect in self.menu_buttons.items():
            if rect.collidepoint(pos):
                return key
        return None

    def hit_test_quit_popup(self, pos: Tuple[int, int]) -> Optional[str]:
        if self.quit_yes_rect.collidepoint(pos):
            return "yes"
        if self.quit_no_rect.collidepoint(pos):
            return "no"
        return None

    def hit_test_result_button(self, pos: Tuple[int, int]) -> Optional[str]:
        for key, rect in self.result_buttons.items():
            if rect.collidepoint(pos):
                return key
        return None

    def render(
        self,
        env: RestaurantEnv,
        state: np.ndarray,
        day_num: int,
        confidence_mean: float,
        confidence_std: float,
        mode_label: str,
        explanation: str,
        control_mode: str = "agent",
        paused: bool = False,
        speed_multiplier: float = 1.0,
        fast_forward: bool = False,
        toast_message: Optional[str] = None,
        nearby_prompt: Optional[str] = None,
        dt: float = 1.0 / 30.0,
        display_coins: Optional[int] = None,
        display_rating: Optional[float] = None,
        warning_text: Optional[str] = None,
        warning_alpha: float = 0.0,
        flip: bool = True,
    ) -> None:
        """Render one 1000x560 frame with speed-scaled capped visual animation."""
        if not paused:
            anim_scale = min(2.0, 8.0 if fast_forward else speed_multiplier)
            self._visual_time += dt * anim_scale

        self.screen.fill(BG_PANEL)
        self._draw_floor_and_walls()
        self._draw_rest_area()
        self._draw_kitchen_and_bell(env)
        self._draw_trash_can(env)
        self._draw_door_and_queue(env)
        self._draw_tables(env)
        self._draw_waiter_path(env)
        self._draw_customers(env)
        if env.helper_active:
            self._draw_helper_npc(env)
        self._draw_waiter_npc(env)
        if nearby_prompt and control_mode in ("play", "manual"):
            self._draw_interaction_prompt(env, nearby_prompt)
        if warning_text and warning_alpha > 0.02:
            sub_exp = explanation if control_mode not in ("play", "manual") else None
            self._draw_warning_banner(warning_text, warning_alpha, sub_exp)
        if toast_message:
            self._draw_toast(toast_message)

        coins_val = env.coins if display_coins is None else int(display_coins)
        rating_val = env.star_rating if display_rating is None else float(display_rating)
        self._draw_top_bar(env, day_num, paused, speed_multiplier, fast_forward, coins_val, rating_val)
        self._draw_hint_bar(env, control_mode)
        self._draw_right_panel(
            env=env,
            state=state,
            confidence_mean=confidence_mean,
            confidence_std=confidence_std,
            mode_label=mode_label,
            explanation=explanation,
            control_mode=control_mode,
        )
        if flip:
            pygame.display.flip()

    # ------------------------------------------------------------------
    # Start Menu
    # ------------------------------------------------------------------
    def render_menu(
        self,
        session_count: int = 0,
        training_active: bool = False,
        training_progress: float = 0.0,
        training_status: str = "",
        using_real_ml: bool = False,
        agent_clock_out: bool = False,
        training_available: bool = True,
    ) -> None:
        self.screen.fill(BG_PANEL)
        header_rect = pygame.Rect(0, 0, WIN_W, 152)
        pygame.draw.rect(self.screen, TOP_BAR_BG, header_rect)
        pygame.draw.line(self.screen, BORDER_CARD, (0, 152), (WIN_W, 152), 2)

        title = self.font_big.render("Self-Aware Waiter", True, TEXT_LIGHT)
        self.screen.blit(title, (WIN_W // 2 - title.get_width() // 2, 26))

        model_name = "Trained ML Agent (NumPy)" if not training_available and using_real_ml else (
            "Trained ML Agent (ml.agent)" if using_real_ml else "Fallback Heuristic Agent"
        )
        sub = self.font_med.render(
            f"{model_name}  |  Recorded human sessions: {session_count}",
            True,
            TEAL if using_real_ml else AMBER,
        )
        self.screen.blit(sub, (WIN_W // 2 - sub.get_width() // 2, 86))

        hint = self.font_small.render(
            "Play: WASD/Arrows + E (or Click)  |  TAB: Handover  |  [ ] \\ Speed (0.25x-4x)  |  Q/ESC: End Run",
            True,
            TEXT_MUTED,
        )
        self.screen.blit(hint, (WIN_W // 2 - hint.get_width() // 2, 118))

        mouse_pos = pygame.mouse.get_pos()
        labels = {
            "play": "Play",
            "agent": "Watch Agent",
            "train": "Training..." if training_active else "Train From My Games",
            "toggle_clock_out": f"Agent may clock out: {'ON' if agent_clock_out else 'OFF'}",
            "quit": "Quit",
        }
        train_tooltip = False
        for key, rect in self.menu_buttons.items():
            hovered = rect.collidepoint(mouse_pos)
            disabled = (training_active and key in ("play", "agent", "train", "toggle_clock_out")) or (
                key == "train" and not training_available
            )
            if key == "train" and not training_available and hovered:
                train_tooltip = True
            if disabled:
                bg, border, fg = (38, 46, 56), BORDER_CARD, (105, 115, 128)
            elif key == "play" and hovered:
                bg, border, fg = TEAL, (150, 245, 224), TEXT_DARK
            elif key == "toggle_clock_out":
                bg = (40, 62, 56) if agent_clock_out else BG_CARD
                border = TEAL if hovered or agent_clock_out else BORDER_CARD
                fg = TEAL if agent_clock_out else TEXT_MUTED
            elif hovered:
                bg, border, fg = (45, 58, 72), TEAL, TEXT_LIGHT
            else:
                bg, border, fg = BG_CARD, BORDER_CARD, TEXT_LIGHT

            pygame.draw.rect(self.screen, bg, rect, border_radius=10)
            pygame.draw.rect(self.screen, border, rect, 2, border_radius=10)
            txt = self.font_med_bold.render(labels[key], True, fg)
            self.screen.blit(
                txt,
                (rect.centerx - txt.get_width() // 2, rect.centery - txt.get_height() // 2),
            )

        if train_tooltip:
            tip_str = "Training is available only in the developer version"
            tip_surf = self.font_small_bold.render(tip_str, True, TEXT_DARK)
            tr = self.menu_buttons["train"]
            tip_rect = pygame.Rect(
                tr.centerx - (tip_surf.get_width() + 20) // 2,
                tr.y - 30,
                tip_surf.get_width() + 20,
                24,
            )
            pygame.draw.rect(self.screen, AMBER, tip_rect, border_radius=6)
            self.screen.blit(
                tip_surf,
                (tip_rect.centerx - tip_surf.get_width() // 2, tip_rect.centery - tip_surf.get_height() // 2),
            )

        bar_w = 460
        bar_x = (WIN_W - bar_w) // 2
        bar_y = 468
        if training_active or training_status:
            if training_active:
                pygame.draw.rect(self.screen, BG_CARD, (bar_x, bar_y, bar_w, 14), border_radius=7)
                fill_w = int(bar_w * float(np.clip(training_progress, 0.0, 1.0)))
                if fill_w > 0:
                    pygame.draw.rect(self.screen, TEAL, (bar_x, bar_y, fill_w, 14), border_radius=7)
            status_txt = self.font_small.render(training_status, True, TEXT_LIGHT)
            self.screen.blit(
                status_txt,
                (WIN_W // 2 - status_txt.get_width() // 2, bar_y + 22),
            )

        pygame.display.flip()

    # ------------------------------------------------------------------
    # Map & Stations (24x14 tiles)
    # ------------------------------------------------------------------
    def _draw_floor_and_walls(self) -> None:
        # Wood floor planks
        for row in range(GRID_H):
            y = FLOOR_TOP + row * TILE_PX
            col_bg = WOOD_A if row % 2 == 0 else WOOD_B
            pygame.draw.rect(self.screen, col_bg, (0, y, SCENE_W, TILE_PX))
            pygame.draw.line(self.screen, WOOD_LINE, (0, y), (SCENE_W, y), 1)
            seam_off = (row * 47) % 90
            for x in range(seam_off, SCENE_W, 90):
                pygame.draw.line(self.screen, WOOD_LINE, (x, y), (x, y + TILE_PX), 1)

        # Outer border walls
        for x in range(GRID_W):
            self._draw_wall_tile(x, 0)
            self._draw_wall_tile(x, GRID_H - 1)
        for y in range(1, GRID_H - 1):
            if y not in (8, 9, 10):
                self._draw_wall_tile(0, y)
            self._draw_wall_tile(GRID_W - 1, y)

    def _draw_wall_tile(self, col: int, row: int) -> None:
        rx, ry = col * TILE_PX, FLOOR_TOP + row * TILE_PX
        pygame.draw.rect(self.screen, WALL_COLOR, (rx, ry, TILE_PX, TILE_PX))
        pygame.draw.rect(self.screen, WALL_TOP, (rx + 1, ry + 1, TILE_PX - 2, TILE_PX - 6))

    def _draw_rest_area(self) -> None:
        rx, ry, rw, rh = REST_AREA_RECT_TILES
        area = pygame.Rect(rx * TILE_PX, FLOOR_TOP + ry * TILE_PX, rw * TILE_PX, rh * TILE_PX)
        pygame.draw.rect(self.screen, REST_RUG, area, border_radius=8)
        pygame.draw.rect(self.screen, (96, 128, 144), area, 2, border_radius=8)

        # Label "REST"
        lbl = self.font_small_bold.render("REST", True, (215, 236, 245))
        self.screen.blit(lbl, (area.x + 8, area.y + 6))

        # Sofa / bench at REST_SEAT_TILE
        sx, sy = REST_SEAT_TILE[0] * TILE_PX, FLOOR_TOP + REST_SEAT_TILE[1] * TILE_PX
        sofa = pygame.Rect(sx - 20, sy - 4, 70, 32)
        pygame.draw.rect(self.screen, (62, 114, 134), sofa, border_radius=7)
        pygame.draw.rect(self.screen, (42, 78, 94), sofa, 2, border_radius=7)
        # Sofa cushions
        pygame.draw.rect(self.screen, (82, 142, 164), (sofa.x + 6, sofa.y + 8, 26, 20), border_radius=4)
        pygame.draw.rect(self.screen, (82, 142, 164), (sofa.x + 38, sofa.y + 8, 26, 20), border_radius=4)

        # Small side table & warm lamp at REST_LAMP_TILE
        lx, ly = REST_LAMP_TILE[0] * TILE_PX + 15, FLOOR_TOP + REST_LAMP_TILE[1] * TILE_PX + 15
        pygame.draw.circle(self.screen, (124, 88, 56), (lx, ly), 12)
        pygame.draw.circle(self.screen, (252, 226, 136), (lx, ly), 7)
        pygame.draw.circle(self.screen, (255, 245, 195), (lx, ly), 3)

    def _draw_kitchen_and_bell(self, env: RestaurantEnv) -> None:
        kx, ky, kw, kh = KITCHEN_RECT_TILES
        rect = pygame.Rect(kx * TILE_PX, FLOOR_TOP + ky * TILE_PX, kw * TILE_PX, kh * TILE_PX)
        pygame.draw.rect(self.screen, COUNTER_EDGE, rect.inflate(4, 4), border_radius=6)
        pygame.draw.rect(self.screen, COUNTER_TOP, rect, border_radius=5)
        pygame.draw.rect(self.screen, (90, 102, 116), rect, 2, border_radius=5)

        k_lbl = self.font_small_bold.render("KITCHEN PICKUP", True, (45, 56, 70))
        self.screen.blit(k_lbl, (rect.x + 10, rect.y + 6))

        stock_pct = int(round(env.stock * 100))
        s_col = RED if env.stock < 0.25 else (AMBER if env.stock < 0.50 else (40, 150, 86))
        s_txt = self.font_tiny.render(f"Stock: {stock_pct}%", True, s_col)
        self.screen.blit(s_txt, (rect.x + 10, rect.y + 24))

        # Ready dishes on pickup pass
        px, py = PICKUP_VISUAL_TILE[0] * TILE_PX + 15, FLOOR_TOP + PICKUP_VISUAL_TILE[1] * TILE_PX + 12
        ready_cnt = env.kitchen_ready_count
        for i in range(min(ready_cnt, 3)):
            dx = px + i * 32
            self._draw_pizza_plate(dx, py, radius=11)
            wob = int(2 * math.sin(self._visual_time * 6.0 + i))
            pygame.draw.line(self.screen, (255, 255, 255), (dx - 3, py - 13), (dx - 3 + wob, py - 19), 1)
            pygame.draw.line(self.screen, (255, 255, 255), (dx + 3, py - 13), (dx + 3 - wob, py - 19), 1)
        if ready_cnt == 0:
            p_tag = self.font_tiny.render("PICKUP", True, (118, 128, 140))
            self.screen.blit(p_tag, (px - 12, py - 6))

        # Service Bell on right end of kitchen counter
        bx, by = BELL_VISUAL_TILE[0] * TILE_PX + 15, FLOOR_TOP + BELL_VISUAL_TILE[1] * TILE_PX + 10
        pygame.draw.line(self.screen, (140, 150, 162), (bx - 28, rect.y + 4), (bx - 28, rect.bottom - 4), 2)
        bell_col = (255, 212, 74) if env.helper_cooldown <= 0 else (165, 165, 170)
        pygame.draw.circle(self.screen, (148, 108, 22), (bx, by + 2), 11)
        pygame.draw.circle(self.screen, bell_col, (bx, by), 9)
        pygame.draw.circle(self.screen, (255, 245, 195), (bx, by - 4), 3)

        b_str = f"BELL ({int(math.ceil(env.helper_cooldown))}s)" if env.helper_cooldown > 0 else "BELL"
        b_lbl = self.font_tiny.render(b_str, True, (48, 58, 70))
        self.screen.blit(b_lbl, (bx - b_lbl.get_width() // 2, rect.y + 6))

    def _draw_trash_can(self, env: RestaurantEnv) -> None:
        tx, ty = TRASH_VISUAL_TILE[0] * TILE_PX + 15, FLOOR_TOP + TRASH_VISUAL_TILE[1] * TILE_PX + 16
        can = pygame.Rect(tx - 15, ty - 14, 30, 30)
        pygame.draw.rect(self.screen, (60, 72, 84), can, border_radius=6)
        pygame.draw.rect(self.screen, (36, 44, 52), can, 2, border_radius=6)
        pygame.draw.rect(self.screen, (88, 102, 116), can.inflate(-8, -8), border_radius=3)

        # Fill meter right below can
        meter = pygame.Rect(tx - 18, ty + 19, 36, 6)
        pygame.draw.rect(self.screen, (32, 40, 48), meter, border_radius=3)
        fill_w = int(36 * min(1.0, env.trash_level))
        if fill_w > 0:
            m_col = RED if env.bin_full else (AMBER if env.trash_level >= 0.65 else GREEN)
            pygame.draw.rect(self.screen, m_col, (meter.x, meter.y, fill_w, 6), border_radius=3)

        lbl = self.font_tiny.render("TRASH", True, TEXT_LIGHT)
        self.screen.blit(lbl, (tx - lbl.get_width() // 2, ty + 27))

        if env.bin_full:
            tag = pygame.Rect(tx - 24, ty - 33, 48, 16)
            pygame.draw.rect(self.screen, RED, tag, border_radius=4)
            ft = self.font_tiny.render("FULL", True, TEXT_LIGHT)
            self.screen.blit(ft, (tag.centerx - ft.get_width() // 2, tag.centery - ft.get_height() // 2))

    def _draw_door_and_queue(self, env: RestaurantEnv) -> None:
        dx, dy = DOOR_TILE[0] * TILE_PX, FLOOR_TOP + (DOOR_TILE[1] - 1) * TILE_PX
        door_rect = pygame.Rect(dx + 2, dy, 14, TILE_PX * 3)
        pygame.draw.rect(self.screen, (132, 92, 62), door_rect, border_radius=4)
        pygame.draw.rect(self.screen, (72, 48, 32), door_rect, 2, border_radius=4)

        mat = pygame.Rect(TILE_PX, FLOOR_TOP + 8 * TILE_PX, TILE_PX * 2, TILE_PX * 4)
        pygame.draw.rect(self.screen, (124, 92, 66), mat, border_radius=6)
        pygame.draw.rect(self.screen, (84, 58, 40), mat, 1, border_radius=6)

        q_badge = pygame.Rect(mat.x + 2, mat.y - 20, 68, 18)
        q_col = RED if len(env.queue) >= 4 else (BG_CARD if len(env.queue) < 2 else (150, 96, 30))
        pygame.draw.rect(self.screen, q_col, q_badge, border_radius=4)
        q_txt = self.font_tiny.render(f"QUEUE {len(env.queue)}/{env.MAX_QUEUE}", True, TEXT_LIGHT)
        self.screen.blit(q_txt, (q_badge.centerx - q_txt.get_width() // 2, q_badge.centery - q_txt.get_height() // 2))

    def _draw_tables(self, env: RestaurantEnv) -> None:
        priorities = env.get_priority_tables()
        prio_map = {tid: rank + 1 for rank, tid in enumerate(priorities)}

        for idx, tb in enumerate(env.tables):
            cx_t, cy_t = TABLE_CENTERS[idx]
            cx, cy = self.tile_to_px(cx_t, cy_t)
            fx, fy = TABLE_FOOTPRINTS[idx]
            # 4 chairs
            for ox, oy in ((0, -34), (0, 34), (-34, 0), (34, 0)):
                pygame.draw.circle(self.screen, (118, 76, 46), (cx + ox, cy + oy), 9)
                pygame.draw.circle(self.screen, (78, 48, 28), (cx + ox, cy + oy), 9, 2)

            # Table shadow + round tabletop inside 2x2 footprint
            pygame.draw.circle(self.screen, (142, 106, 70), (cx + 2, cy + 3), 28)
            top_col = (234, 218, 192) if tb.state != "dirty" else (194, 172, 146)
            pygame.draw.circle(self.screen, top_col, (cx, cy), 28)
            pygame.draw.circle(self.screen, (118, 82, 52), (cx, cy), 28, 3)

            if tb.state == "free":
                lbl = self.font_small_bold.render(f"T{tb.table_id + 1}", True, (132, 108, 86))
                self.screen.blit(lbl, (cx - lbl.get_width() // 2, cy - lbl.get_height() // 2))
            elif tb.state == "eating":
                self._draw_pizza_plate(cx, cy, radius=11)
            elif tb.state == "dirty":
                pygame.draw.circle(self.screen, (218, 214, 206), (cx - 8, cy - 5), 7)
                pygame.draw.circle(self.screen, (158, 118, 84), (cx + 8, cy + 5), 5)
                tag = pygame.Rect(cx - 23, cy - 10, 46, 20)
                pygame.draw.rect(self.screen, RED, tag, border_radius=5)
                dt = self.font_tiny.render("DIRTY", True, TEXT_LIGHT)
                self.screen.blit(dt, (tag.centerx - dt.get_width() // 2, tag.centery - dt.get_height() // 2))

            # Priority badge (1-3)
            p_num = prio_map.get(tb.table_id)
            if p_num is not None:
                px, py = cx + 22, cy + 22
                b_col = TEAL if p_num == 1 else (AMBER if p_num == 2 else (130, 150, 170))
                pygame.draw.circle(self.screen, BG_PANEL, (px, py), 11)
                pygame.draw.circle(self.screen, b_col, (px, py), 9)
                nt = self.font_tiny.render(str(p_num), True, TEXT_DARK)
                self.screen.blit(nt, (px - nt.get_width() // 2, py - nt.get_height() // 2))

            _ = (fx, fy)

    def _draw_pizza_plate(self, cx: int, cy: int, radius: int = 11) -> None:
        pygame.draw.circle(self.screen, (248, 248, 250), (cx, cy), radius)
        pygame.draw.circle(self.screen, (176, 184, 192), (cx, cy), radius, 1)
        pygame.draw.circle(self.screen, (224, 162, 68), (cx, cy), max(3, radius - 3))
        pygame.draw.circle(self.screen, (248, 208, 98), (cx, cy), max(2, radius - 5))
        for ox, oy in ((-2, -2), (3, -1), (0, 2)):
            pygame.draw.circle(self.screen, (206, 56, 48), (cx + ox, cy + oy), 2)

    # ------------------------------------------------------------------
    # Procedural Human Characters (Waiter, Customers, Helper)
    # ------------------------------------------------------------------
    def _draw_human_character(
        self,
        cx: int,
        cy: int,
        shirt_col: Tuple[int, int, int],
        skin_col: Tuple[int, int, int],
        hair_col: Tuple[int, int, int],
        facing: str = "down",
        walk_phase: float = 0.0,
        walking: bool = False,
        apron: bool = False,
        sitting: bool = False,
        tired: bool = False,
        wiping: bool = False,
        carrying: str = "empty",
    ) -> None:
        """Draw a procedural top-down/3-quarter human character with limbs & animation."""
        # Ground shadow
        pygame.draw.ellipse(self.screen, (124, 92, 60), (cx - 11, cy + 7, 22, 9))

        swing = math.sin(walk_phase) * 5.0 if walking else 0.0
        wipe_swing = math.sin(self._visual_time * 14.0) * 6.0 if wiping else 0.0
        head_drop = 2 if tired else 0

        # Legs (hidden or tucked when sitting)
        if not sitting:
            leg_col = (44, 52, 64)
            pygame.draw.line(self.screen, leg_col, (cx - 4, cy + 4), (cx - 4, int(cy + 11 + swing)), 4)
            pygame.draw.line(self.screen, leg_col, (cx + 4, cy + 4), (cx + 4, int(cy + 11 - swing)), 4)

        # Torso (shirt)
        torso = pygame.Rect(cx - 8, cy - 6, 16, 13)
        pygame.draw.rect(self.screen, shirt_col, torso, border_radius=5)
        pygame.draw.rect(self.screen, (32, 38, 46), torso, 1, border_radius=5)

        # Waiter white apron + bow tie
        if apron:
            apron_rect = pygame.Rect(cx - 6, cy - 2, 12, 9)
            pygame.draw.rect(self.screen, (242, 246, 250), apron_rect, border_radius=3)
            pygame.draw.circle(self.screen, (210, 52, 60), (cx, cy - 5), 2)

        # Arms
        arm_lx, arm_ly = cx - 9, int(cy + 2 - swing * 0.6)
        arm_rx, arm_ry = cx + 9, int(cy + 2 + swing * 0.6 + wipe_swing)
        if carrying in ("tray", "garbage"):
            arm_rx = cx + 11 if facing != "left" else cx - 11
            arm_ry = cy - 1
        pygame.draw.line(self.screen, shirt_col, (cx - 7, cy - 3), (arm_lx, arm_ly), 4)
        pygame.draw.line(self.screen, shirt_col, (cx + 7, cy - 3), (arm_rx, arm_ry), 4)
        pygame.draw.circle(self.screen, skin_col, (arm_lx, arm_ly), 3)
        pygame.draw.circle(self.screen, skin_col, (arm_rx, arm_ry), 3)

        # Head + hair
        hx, hy = cx, cy - 12 + head_drop
        pygame.draw.circle(self.screen, skin_col, (hx, hy), 7)
        pygame.draw.circle(self.screen, (42, 42, 48), (hx, hy), 7, 1)
        # Hair cap shifted slightly by facing
        hair_rect = pygame.Rect(hx - 7, hy - 8, 14, 7)
        pygame.draw.ellipse(self.screen, hair_col, hair_rect)
        if facing != "up":
            ex_off = -2 if facing == "left" else (2 if facing == "right" else 0)
            pygame.draw.circle(self.screen, (30, 32, 38), (hx - 2 + ex_off, hy + 1), 1)
            pygame.draw.circle(self.screen, (30, 32, 38), (hx + 2 + ex_off, hy + 1), 1)

        # Carried item rendered visibly in hand
        if carrying == "tray":
            tx = cx + 13 if facing != "left" else cx - 13
            ty = cy - 4
            pygame.draw.circle(self.screen, (196, 206, 216), (tx, ty), 9)
            pygame.draw.circle(self.screen, (96, 108, 120), (tx, ty), 9, 1)
            self._draw_pizza_plate(tx, ty, radius=7)
        elif carrying == "garbage":
            gx = cx + 12 if facing != "left" else cx - 12
            gy = cy + 3
            pygame.draw.circle(self.screen, (48, 56, 62), (gx, gy), 7)
            pygame.draw.circle(self.screen, (28, 34, 38), (gx, gy), 7, 1)
            pygame.draw.line(self.screen, (200, 205, 210), (gx - 3, gy - 6), (gx + 3, gy - 6), 2)

        # Tired sweat drop
        if tired and not sitting:
            pygame.draw.circle(self.screen, (110, 200, 255), (hx + 8, hy - 2), 2)

    def _draw_waiter_path(self, env: RestaurantEnv) -> None:
        path = env.waiter_path
        if not path:
            return
        pts: List[Tuple[int, int]] = [self.tile_to_px(*env.waiter_pos)]
        for col, row in path:
            pts.append(self.tile_to_px(col + 0.5, row + 0.5))
        for i in range(len(pts) - 1):
            self._draw_dashed_line(pts[i], pts[i + 1], TEAL)
        pygame.draw.circle(self.screen, TEAL, pts[-1], 6, 2)

    def _draw_dashed_line(self, p1: Tuple[int, int], p2: Tuple[int, int], color: Tuple[int, int, int]) -> None:
        x1, y1 = p1
        x2, y2 = p2
        dist = math.hypot(x2 - x1, y2 - y1)
        if dist < 4:
            return
        step = 10.0
        ux, uy = (x2 - x1) / dist, (y2 - y1) / dist
        d = 0.0
        while d < dist:
            end = min(dist, d + 5.5)
            pygame.draw.line(
                self.screen,
                color,
                (int(x1 + ux * d), int(y1 + uy * d)),
                (int(x1 + ux * end), int(y1 + uy * end)),
                2,
            )
            d += step

    def _draw_waiter_npc(self, env: RestaurantEnv) -> None:
        wx, wy = self.tile_to_px(*env.waiter_pos)
        is_walking = env.waiter_anim == "walk"
        is_resting = env.waiter_anim == "rest"
        is_wiping = env.waiter_anim in ("wipe", "dump")
        is_tired = env.stamina < 0.30

        # Cap visual walk phase rate via self._visual_time when walking
        phase = self._visual_time * 10.0 if is_walking else 0.0

        self._draw_human_character(
            cx=wx,
            cy=wy,
            shirt_col=(36, 48, 62),
            skin_col=SKIN_COLORS[0],
            hair_col=HAIR_COLORS[0],
            facing=env.waiter_facing,
            walk_phase=phase,
            walking=is_walking,
            apron=True,
            sitting=is_resting,
            tired=is_tired,
            wiping=is_wiping,
            carrying=env.waiter_carrying,
        )

        # Zzz floating animation at Rest area
        if is_resting:
            bob = int(4 * math.sin(self._visual_time * 3.0))
            z1 = self.font_small_bold.render("Zzz", True, (186, 230, 253))
            self.screen.blit(z1, (wx + 8, wy - 34 + bob))

        # Bell ring ripple
        if env.waiter_anim == "bell":
            r = 10 + int((self._visual_time * 24) % 12)
            pygame.draw.circle(self.screen, AMBER, (wx, wy - 14), r, 2)

    def _draw_helper_npc(self, env: RestaurantEnv) -> None:
        hx, hy = self.tile_to_px(*env.helper_pos)
        self._draw_human_character(
            cx=hx,
            cy=hy,
            shirt_col=(78, 102, 224),
            skin_col=SKIN_COLORS[1],
            hair_col=HAIR_COLORS[1],
            facing=env.helper_facing,
            walk_phase=self._visual_time * 11.0,
            walking=True,
            apron=False,
        )
        tag = pygame.Rect(hx - 24, hy - 34, 48, 14)
        pygame.draw.rect(self.screen, (66, 86, 202), tag, border_radius=4)
        ht = self.font_tiny.render("HELPER", True, TEXT_LIGHT)
        self.screen.blit(ht, (tag.centerx - ht.get_width() // 2, tag.y + 1))

    def _draw_customers(self, env: RestaurantEnv) -> None:
        # Queued customers
        for cust in env.queue:
            self._draw_single_customer(cust, show_patience=True, bubble=None)

        # Seated / walking-in customers
        for tb in env.tables:
            if tb.customer is None:
                continue
            bubble = None
            if tb.state == "waiting_order":
                bubble = ("order", False)
            elif tb.state == "waiting_food":
                bubble = ("pizza", tb.food_ready)
            self._draw_single_customer(
                tb.customer,
                show_patience=tb.state in ("waiting_order", "waiting_food"),
                bubble=bubble,
            )

        # Leaving customers walking out the door
        for cust in env.leaving_customers:
            self._draw_single_customer(cust, show_patience=False, bubble=None)

    def _draw_single_customer(
        self,
        cust: Customer,
        show_patience: bool,
        bubble: Optional[Tuple[str, bool]],
    ) -> None:
        cx, cy = self.tile_to_px(cust.pos[0], cust.pos[1])
        walking = cust.visual_state in ("walking_in", "leaving")
        sitting = cust.visual_state == "seated"
        self._draw_human_character(
            cx=cx,
            cy=cy,
            shirt_col=SHIRT_COLORS[cust.color_idx % len(SHIRT_COLORS)],
            skin_col=SKIN_COLORS[cust.skin_idx % len(SKIN_COLORS)],
            hair_col=HAIR_COLORS[cust.hair_idx % len(HAIR_COLORS)],
            facing=cust.facing,
            walk_phase=self._visual_time * 9.0 if walking else 0.0,
            walking=walking,
            sitting=sitting,
        )
        if show_patience:
            self._draw_patience_bar(cx - 18, cy - 26, 36, 5, cust.normalized_patience)
        if bubble is not None:
            kind, ready = bubble
            if kind == "order":
                self._draw_speech_bubble(cx + 12, cy - 30, text="Order")
            elif kind == "pizza":
                self._draw_speech_bubble(cx + 12, cy - 30, pizza=True, ready=ready)

    def _draw_patience_bar(self, x: int, y: int, w: int, h: int, val: float) -> None:
        val = float(np.clip(val, 0.0, 1.0))
        pygame.draw.rect(self.screen, (28, 34, 42), (x, y, w, h), border_radius=3)
        col = GREEN if val >= 0.55 else (AMBER if val >= 0.28 else RED)
        fw = max(1, int(w * val)) if val > 0 else 0
        if fw > 0:
            pygame.draw.rect(self.screen, col, (x, y, fw, h), border_radius=3)

    def _draw_speech_bubble(
        self,
        x: int,
        y: int,
        text: Optional[str] = None,
        pizza: bool = False,
        ready: bool = False,
    ) -> None:
        bw = 46 if text else 34
        bh = 22
        rect = pygame.Rect(x, y, bw, bh)
        bg = (255, 255, 255) if not ready else (225, 255, 245)
        border = (70, 82, 96) if not ready else TEAL
        pygame.draw.rect(self.screen, bg, rect, border_radius=7)
        pygame.draw.rect(self.screen, border, rect, 2, border_radius=7)
        if text:
            lbl = self.font_tiny.render(text, True, TEXT_DARK)
            self.screen.blit(lbl, (rect.centerx - lbl.get_width() // 2, rect.centery - lbl.get_height() // 2))
        elif pizza:
            self._draw_pizza_plate(rect.centerx, rect.centery, radius=8)

    def _draw_interaction_prompt(self, env: RestaurantEnv, prompt: str) -> None:
        wx, wy = self.tile_to_px(*env.waiter_pos)
        txt = self.font_small_bold.render(prompt, True, TEXT_DARK)
        pw = txt.get_width() + 16
        ph = 22
        px = max(8, min(SCENE_W - pw - 8, wx - pw // 2))
        py = max(FLOOR_TOP + 6, wy - 48)
        rect = pygame.Rect(px, py, pw, ph)
        pygame.draw.rect(self.screen, (254, 243, 199), rect, border_radius=6)
        pygame.draw.rect(self.screen, AMBER, rect, 2, border_radius=6)
        self.screen.blit(txt, (rect.centerx - txt.get_width() // 2, rect.centery - txt.get_height() // 2))

    def _draw_warning_banner(
        self,
        text: str,
        alpha_frac: float,
        agent_explain: Optional[str] = None,
    ) -> None:
        alpha = int(np.clip(alpha_frac, 0.0, 1.0) * 235)
        w_txt = self.font_small_bold.render(text, True, TEXT_DARK)
        bw = min(SCENE_W - 24, max(340, w_txt.get_width() + 34))
        bh = 28 if not agent_explain else 46
        surf = pygame.Surface((bw, bh), pygame.SRCALPHA)
        pygame.draw.rect(surf, (AMBER[0], AMBER[1], AMBER[2], alpha), (0, 0, bw, bh), border_radius=8)
        pygame.draw.rect(surf, (146, 64, 14, alpha), (0, 0, bw, bh), 2, border_radius=8)
        surf.blit(w_txt, (bw // 2 - w_txt.get_width() // 2, 6))
        if agent_explain:
            e_txt = self.font_tiny.render(agent_explain[:86], True, TEXT_DARK)
            surf.blit(e_txt, (bw // 2 - e_txt.get_width() // 2, 26))
        self.screen.blit(surf, (SCENE_W // 2 - bw // 2, FLOOR_TOP + 8))

    def _draw_toast(self, message: str) -> None:
        txt = self.font_small_bold.render(message, True, TEXT_DARK)
        pad_x = 14
        rect = pygame.Rect(
            SCENE_W // 2 - (txt.get_width() + 2 * pad_x) // 2,
            FLOOR_TOP + FLOOR_H - 32,
            txt.get_width() + 2 * pad_x,
            24,
        )
        pygame.draw.rect(self.screen, TEAL, rect, border_radius=8)
        self.screen.blit(txt, (rect.centerx - txt.get_width() // 2, rect.centery - txt.get_height() // 2))

    # ------------------------------------------------------------------
    # Top HUD Bar (with 44x44 speed widget + End Run) & Slim Bottom Hint Bar
    # ------------------------------------------------------------------
    def _draw_top_bar(
        self,
        env: RestaurantEnv,
        day_num: int,
        paused: bool,
        speed_multiplier: float,
        fast_forward: bool,
        coins_val: int,
        rating_val: float,
    ) -> None:
        pygame.draw.rect(self.screen, TOP_BAR_BG, (0, 0, SCENE_W, TOP_BAR_H))
        pygame.draw.line(self.screen, BORDER_CARD, (0, TOP_BAR_H - 1), (SCENE_W, TOP_BAR_H - 1), 1)

        # Coins
        pygame.draw.circle(self.screen, (245, 198, 60), (22, 28), 11)
        pygame.draw.circle(self.screen, (196, 144, 24), (22, 28), 11, 2)
        c_sym = self.font_small_bold.render("$", True, (112, 76, 8))
        self.screen.blit(c_sym, (22 - c_sym.get_width() // 2, 28 - c_sym.get_height() // 2))
        c_col = RED if coins_val < 0 else TEXT_LIGHT
        coin_txt = self.font_med_bold.render(f"{coins_val}", True, c_col)
        self.screen.blit(coin_txt, (38, 19))

        # Day N + game clock
        sec_int = int(env.game_time)
        day_str = f"Day {day_num} | {sec_int // 60}:{sec_int % 60:02d}"
        day_txt = self.font_med_bold.render(day_str, True, TEXT_LIGHT)
        self.screen.blit(day_txt, (94, 19))

        # Speed control widget (- [44x44], Speed: 1x / Paused, + [44x44])
        for rect, sym in ((self.speed_dec_rect, "-"), (self.speed_inc_rect, "+")):
            pygame.draw.rect(self.screen, BG_CARD, rect, border_radius=8)
            pygame.draw.rect(self.screen, BORDER_CARD, rect, 2, border_radius=8)
            st = self.font_med_bold.render(sym, True, TEXT_LIGHT)
            self.screen.blit(st, (rect.centerx - st.get_width() // 2, rect.centery - st.get_height() // 2))

        if paused:
            sp_str, sp_col = "Paused", AMBER
        elif fast_forward:
            sp_str, sp_col = "Speed: 8x", AMBER
        else:
            sp_str, sp_col = f"Speed: {format_speed_label(speed_multiplier)}", TEAL
        sp_txt = self.font_small_bold.render(sp_str, True, sp_col)
        sp_center = (self.speed_dec_rect.right + self.speed_inc_rect.left) // 2
        self.screen.blit(sp_txt, (sp_center - sp_txt.get_width() // 2, 20))

        # End Run button (72x44 >= 44px)
        pygame.draw.rect(self.screen, (72, 42, 46), self.end_run_rect, border_radius=8)
        pygame.draw.rect(self.screen, RED, self.end_run_rect, 1, border_radius=8)
        er_txt = self.font_tiny.render("End Run", True, TEXT_LIGHT)
        self.screen.blit(
            er_txt,
            (self.end_run_rect.centerx - er_txt.get_width() // 2, self.end_run_rect.centery - er_txt.get_height() // 2),
        )

        # Rush indicator pill if active
        if env.rush_active:
            r_pill = pygame.Rect(474, 16, 62, 24)
            pygame.draw.rect(self.screen, RED, r_pill, border_radius=6)
            rt = self.font_tiny.render(f"RUSH {int(env.rush_timer)}s", True, TEXT_LIGHT)
            self.screen.blit(rt, (r_pill.centerx - rt.get_width() // 2, r_pill.centery - rt.get_height() // 2))

        # Star rating (right)
        star_start_x = SCENE_W - 122
        for i in range(5):
            sx = star_start_x + i * 18
            filled = rating_val >= (i + 0.75)
            col = (248, 206, 70) if filled else (76, 88, 102)
            self._draw_star(sx, 28, 6, col)
        r_txt = self.font_small_bold.render(f"{rating_val:.1f}", True, TEXT_LIGHT)
        self.screen.blit(r_txt, (SCENE_W - 32, 20))

    def _draw_star(self, cx: int, cy: int, radius: int, color: Tuple[int, int, int]) -> None:
        pts = []
        for i in range(10):
            ang = math.radians(i * 36 - 90)
            r = radius if i % 2 == 0 else radius * 0.45
            pts.append((cx + int(r * math.cos(ang)), cy + int(r * math.sin(ang))))
        pygame.draw.polygon(self.screen, color, pts)

    def _draw_hint_bar(self, env: RestaurantEnv, control_mode: str) -> None:
        """Slim bottom hint bar (NO action buttons): carrying icon, current task, controls."""
        y0 = WIN_H - HINT_BAR_H
        pygame.draw.rect(self.screen, HINT_BAR_BG, (0, y0, SCENE_W, HINT_BAR_H))
        pygame.draw.line(self.screen, BORDER_CARD, (0, y0), (SCENE_W, y0), 1)

        # Carrying pill with icon
        carry_rect = pygame.Rect(14, y0 + 12, 185, 34)
        pygame.draw.rect(self.screen, BG_CARD, carry_rect, border_radius=8)
        pygame.draw.rect(self.screen, BORDER_CARD, carry_rect, 1, border_radius=8)

        if env.waiter_carrying == "tray":
            self._draw_pizza_plate(carry_rect.x + 20, carry_rect.centery, radius=9)
            t_label = f"Tray: Pizza (T{(env.carrying_table_id or 0) + 1})"
            c_col = TEAL
        elif env.waiter_carrying == "garbage":
            pygame.draw.circle(self.screen, (52, 60, 68), (carry_rect.x + 20, carry_rect.centery), 8)
            pygame.draw.circle(self.screen, AMBER, (carry_rect.x + 20, carry_rect.centery), 8, 1)
            t_label = "Carrying: Garbage"
            c_col = AMBER
        else:
            pygame.draw.circle(self.screen, TEXT_MUTED, (carry_rect.x + 20, carry_rect.centery), 6, 2)
            t_label = "Hands: Empty"
            c_col = TEXT_LIGHT

        ct = self.font_small_bold.render(t_label, True, c_col)
        self.screen.blit(ct, (carry_rect.x + 38, carry_rect.centery - ct.get_height() // 2))

        # Current physical task box
        task_rect = pygame.Rect(210, y0 + 12, 496, 34)
        pygame.draw.rect(self.screen, BG_CARD, task_rect, border_radius=8)
        pygame.draw.rect(self.screen, BORDER_CARD, task_rect, 1, border_radius=8)
        task_txt = self.font_small.render(f"Task: {env.current_task_text}", True, TEXT_LIGHT)
        self.screen.blit(task_txt, (task_rect.x + 12, task_rect.centery - task_txt.get_height() // 2))

        # Slim controls line
        if control_mode in ("play", "manual"):
            ctrl = "WASD/Arrows: Walk | E: Interact | Click: Auto-walk | TAB: Agent takeover | [ ] \\: Speed | SPACE: Pause"
        else:
            ctrl = "Agent walking physically | TAB: Take control | [ ] \\: Speed (0.25x-4x) | Hold F: 8x FF | R/S/T: Stress"
        c_surf = self.font_tiny.render(ctrl, True, TEXT_MUTED)
        self.screen.blit(c_surf, (16, y0 + 56))

    # ------------------------------------------------------------------
    # Right 280px Self-Awareness Panel (#171E26)
    # ------------------------------------------------------------------
    def _draw_right_panel(
        self,
        env: RestaurantEnv,
        state: np.ndarray,
        confidence_mean: float,
        confidence_std: float,
        mode_label: str,
        explanation: str,
        control_mode: str,
    ) -> None:
        px = SCENE_W
        pygame.draw.rect(self.screen, BG_PANEL, (px, 0, PANEL_W, WIN_H))
        pygame.draw.line(self.screen, BORDER_CARD, (px, 0), (px, WIN_H), 2)

        pad = 16
        inner_x = px + pad
        inner_w = PANEL_W - 2 * pad

        title = self.font_title.render("Waiter agent", True, TEXT_LIGHT)
        self.screen.blit(title, (inner_x, 12))

        sub_map = {
            "play": "Control: YOU  (TAB -> Agent)",
            "manual": "Control: YOU  (TAB -> Agent)",
            "agent": "Control: AGENT  (TAB -> You)",
            "heuristic": "Control: Heuristic Baseline",
            "random": "Control: Random Baseline",
        }
        sub = self.font_tiny.render(sub_map.get(control_mode, f"Mode: {control_mode}"), True, TEXT_MUTED)
        self.screen.blit(sub, (inner_x, 38))

        norm_mode = mode_label.strip().upper()
        badge_col = GREEN if norm_mode == "NORMAL" else (AMBER if norm_mode == "CAUTIOUS" else RED)
        badge_rect = pygame.Rect(inner_x, 58, inner_w, 30)
        pygame.draw.rect(self.screen, badge_col, badge_rect, border_radius=8)
        badge_txt = self.font_med_bold.render(norm_mode, True, TEXT_DARK)
        self.screen.blit(
            badge_txt,
            (badge_rect.centerx - badge_txt.get_width() // 2, badge_rect.centery - badge_txt.get_height() // 2),
        )

        is_human = control_mode in ("play", "manual")
        pct = int(round(float(np.clip(confidence_mean, 0.0, 1.0)) * 100))
        std_pct = int(round(float(np.clip(confidence_std, 0.0, 1.0)) * 100))
        q_str = f"Agent thinks: {pct}%" if is_human else "Can I serve everyone in time?"
        self.screen.blit(self.font_small.render(q_str, True, TEXT_MUTED), (inner_x, 98))

        big_txt = self.font_big.render(f"{pct}%", True, badge_col)
        self.screen.blit(big_txt, (inner_x, 114))

        unc_txt = self.font_tiny.render(
            f"+/-{std_pct}% unc | Served: {env.total_served}  Angry: {env.total_angry}",
            True,
            TEXT_MUTED,
        )
        self.screen.blit(unc_txt, (inner_x, 160))

        # 3 resource bars
        self._draw_metric_bar(inner_x, 184, inner_w, "Stamina", float(state[0]))
        self._draw_metric_bar(inner_x, 224, inner_w, "Cleanliness", float(state[1]))
        self._draw_metric_bar(inner_x, 264, inner_w, "Kitchen stock", float(state[2]))

        # Physical status strip (Task + Carried item)
        carry_name = (
            f"Pizza (T{(env.carrying_table_id or 0) + 1})"
            if env.waiter_carrying == "tray"
            else ("Garbage bag" if env.waiter_carrying == "garbage" else "Empty hands")
        )
        task_line = env.current_task_text[:34]
        self.screen.blit(self.font_tiny.render(f"Task: {task_line}", True, TEAL), (inner_x, 306))
        self.screen.blit(self.font_tiny.render(f"Carrying: {carry_name}", True, TEXT_MUTED), (inner_x, 323))

        # DECISION card
        box_rect = pygame.Rect(inner_x, 344, inner_w, 152)
        pygame.draw.rect(self.screen, BG_CARD, box_rect, border_radius=8)
        pygame.draw.rect(self.screen, BORDER_CARD, box_rect, 1, border_radius=8)
        self.screen.blit(self.font_small_bold.render("DECISION", True, TEAL), (box_rect.x + 12, box_rect.y + 10))

        wrapped = self._wrap_text(explanation, self.font_small, inner_w - 24)
        line_y = box_rect.y + 30
        for line in wrapped:
            if line_y + 16 > box_rect.bottom - 10:
                break
            self.screen.blit(self.font_small.render(line, True, TEXT_LIGHT), (box_rect.x + 12, line_y))
            line_y += 17

        # Footer keys
        stock_key = "K" if control_mode in ("play", "manual") else "S"
        self.screen.blit(
            self.font_tiny.render(f"[R] Rush  [{stock_key}] Stock 10%  [T] Stamina 20%", True, TEXT_MUTED),
            (inner_x, 510),
        )
        self.screen.blit(
            self.font_tiny.render("[Space] Pause  [\\] 1x  [Q/Esc] End Run", True, TEXT_MUTED),
            (inner_x, 528),
        )

    def _draw_metric_bar(self, x: int, y: int, w: int, label: str, value: float) -> None:
        val = float(np.clip(value, 0.0, 1.0))
        pct = int(round(val * 100))
        self.screen.blit(self.font_small.render(label, True, TEXT_LIGHT), (x, y))
        val_txt = self.font_small_bold.render(f"{pct}%", True, TEXT_LIGHT)
        self.screen.blit(val_txt, (x + w - val_txt.get_width(), y))

        bar_y = y + 18
        pygame.draw.rect(self.screen, BG_CARD, (x, bar_y, w, 10), border_radius=5)
        col = GREEN if val >= 0.6 else (AMBER if val >= 0.3 else RED)
        fill_w = int(w * val)
        if fill_w > 0:
            pygame.draw.rect(self.screen, col, (x, bar_y, fill_w, 10), border_radius=5)

    @staticmethod
    def _wrap_text(text: str, font: pygame.font.Font, max_width: int) -> List[str]:
        words = text.split()
        if not words:
            return [""]
        lines: List[str] = []
        current = words[0]
        for word in words[1:]:
            candidate = f"{current} {word}"
            if font.size(candidate)[0] <= max_width:
                current = candidate
            else:
                lines.append(current)
                current = word
        lines.append(current)
        return lines

    def _draw_dim_backdrop(self, alpha: int = 175) -> None:
        overlay = pygame.Surface((WIN_W, WIN_H), pygame.SRCALPHA)
        overlay.fill((12, 16, 22, alpha))
        self.screen.blit(overlay, (0, 0))

    def render_day_complete_overlay(
        self,
        day_num: int,
        day_summary: Dict,
        countdown_secs: float,
    ) -> None:
        """Short ~4s inter-day overlay before Day N+1 starts automatically."""
        self._draw_dim_backdrop(170)
        card = pygame.Rect(WIN_W // 2 - 220, WIN_H // 2 - 115, 440, 230)
        pygame.draw.rect(self.screen, BG_PANEL, card, border_radius=14)
        pygame.draw.rect(self.screen, GREEN, card, 2, border_radius=14)

        hdr = self.font_title.render(f"DAY {day_num} COMPLETE", True, GREEN)
        self.screen.blit(hdr, (card.centerx - hdr.get_width() // 2, card.y + 20))

        earned = int(day_summary.get("earned", 0))
        lost = int(day_summary.get("lost", 0))
        net = int(day_summary.get("net", 0))
        served = int(day_summary.get("served", 0))
        angry = int(day_summary.get("angry_left", 0))

        l1 = self.font_med_bold.render(
            f"Earned: +{earned}   |   Lost: -{lost}   |   Net: {net:+d} coins",
            True,
            TEXT_LIGHT,
        )
        self.screen.blit(l1, (card.centerx - l1.get_width() // 2, card.y + 70))

        l2 = self.font_med.render(
            f"Served: {served}  |  Angry leaves: {angry}",
            True,
            TEXT_MUTED,
        )
        self.screen.blit(l2, (card.centerx - l2.get_width() // 2, card.y + 106))

        rem = max(0.0, float(countdown_secs))
        l3 = self.font_small_bold.render(
            f"Starting Day {day_num + 1} in {rem:.1f}s  (SPACE to skip)",
            True,
            TEAL,
        )
        self.screen.blit(l3, (card.centerx - l3.get_width() // 2, card.y + 166))
        pygame.display.flip()

    def render_quit_confirm_overlay(self, day_num: int, run_net: int) -> None:
        """Modal confirmation popup on Q / ESC / End Run."""
        self._draw_dim_backdrop(185)
        card = pygame.Rect(WIN_W // 2 - 230, WIN_H // 2 - 90, 460, 180)
        pygame.draw.rect(self.screen, BG_PANEL, card, border_radius=14)
        pygame.draw.rect(self.screen, AMBER, card, 2, border_radius=14)

        title = self.font_title.render("End Run?", True, AMBER)
        self.screen.blit(title, (card.centerx - title.get_width() // 2, card.y + 18))

        q = self.font_med.render(
            f"End the run now? Day {day_num}, net {run_net:+d} coins",
            True,
            TEXT_LIGHT,
        )
        self.screen.blit(q, (card.centerx - q.get_width() // 2, card.y + 60))

        for rect, lbl, bg, brd, fg in (
            (self.quit_yes_rect, "Yes (Y)", RED, RED, TEXT_LIGHT),
            (self.quit_no_rect, "Keep playing (N)", TEAL, TEAL, TEXT_DARK),
        ):
            pygame.draw.rect(self.screen, bg, rect, border_radius=8)
            pygame.draw.rect(self.screen, brd, rect, 2, border_radius=8)
            t = self.font_small_bold.render(lbl, True, fg)
            self.screen.blit(t, (rect.centerx - t.get_width() // 2, rect.centery - t.get_height() // 2))

        pygame.display.flip()

    def render_run_over_overlay(
        self,
        end_reason: str,
        end_message: str,
        player_label: str,
        run_totals: Dict,
        ledger: Dict,
        day_history: List[Dict],
        is_new_record: bool = False,
        agent_final_mode: Optional[str] = None,
        agent_final_conf: Optional[float] = None,
        agent_insight: Optional[str] = None,
        scroll_offset: int = 0,
    ) -> None:
        """Full itemized RUN OVER / GAME OVER / DAY COMPLETE result screen."""
        from env.constants import END_REASON_TIME_UP, FAILURE_END_REASONS

        self._draw_dim_backdrop(210)
        card = pygame.Rect(42, 22, WIN_W - 84, WIN_H - 44)
        pygame.draw.rect(self.screen, BG_PANEL, card, border_radius=14)

        is_failure = end_reason in FAILURE_END_REASONS
        is_time_up = end_reason == END_REASON_TIME_UP
        if is_time_up:
            title_str, title_col = "DAY COMPLETE", GREEN
        elif is_failure:
            title_str, title_col = "GAME OVER", RED
        else:
            title_str, title_col = "RUN OVER", AMBER
        pygame.draw.rect(self.screen, title_col, card, 2, border_radius=14)

        # Header title + New record badge
        t_surf = self.font_title.render(title_str, True, title_col)
        self.screen.blit(t_surf, (card.x + 24, card.y + 16))

        if is_new_record:
            rec_rect = pygame.Rect(card.x + 210, card.y + 15, 130, 26)
            pygame.draw.rect(self.screen, (245, 198, 60), rec_rect, border_radius=6)
            rt = self.font_small_bold.render("NEW RECORD!", True, TEXT_DARK)
            self.screen.blit(rt, (rec_rect.centerx - rt.get_width() // 2, rec_rect.centery - rt.get_height() // 2))

        who_str = f"Played by: {player_label}"
        if agent_final_mode is not None and agent_final_conf is not None and "Agent" in player_label:
            who_str += f"  ({agent_final_mode}, {int(round(agent_final_conf * 100))}% conf)"
        who_surf = self.font_small.render(who_str, True, TEXT_LIGHT)
        self.screen.blit(who_surf, (card.right - who_surf.get_width() - 24, card.y + 20))

        # Reason card with icon
        r_box = pygame.Rect(card.x + 24, card.y + 52, card.w - 48, 46)
        pygame.draw.rect(self.screen, BG_CARD, r_box, border_radius=8)
        pygame.draw.rect(self.screen, BORDER_CARD, r_box, 1, border_radius=8)
        icon_col = RED if is_failure else (GREEN if is_time_up else AMBER)
        pygame.draw.circle(self.screen, icon_col, (r_box.x + 22, r_box.centery), 12)
        icon_char = "!" if is_failure else ("OK" if is_time_up else "X")
        ic = self.font_small_bold.render(icon_char, True, TEXT_DARK)
        self.screen.blit(ic, (r_box.x + 22 - ic.get_width() // 2, r_box.centery - ic.get_height() // 2))

        r_txt = self.font_small_bold.render(end_message[:95], True, TEXT_LIGHT)
        self.screen.blit(r_txt, (r_box.x + 44, r_box.y + 7))
        if agent_insight:
            ins_txt = self.font_tiny.render(agent_insight[:105], True, TEAL)
            self.screen.blit(ins_txt, (r_box.x + 44, r_box.y + 25))
        else:
            stats_line = (
                f"Days survived: {run_totals['days_survived']}  |  "
                f"Served: {run_totals['served']}  |  "
                f"Angry: {run_totals['angry_left']}  |  "
                f"Rating: {run_totals['star_rating']:.1f}/5"
            )
            self.screen.blit(self.font_tiny.render(stats_line, True, TEXT_MUTED), (r_box.x + 44, r_box.y + 25))

        # Left column: Itemized Coins Ledger
        left_rect = pygame.Rect(card.x + 24, card.y + 108, 415, 290)
        pygame.draw.rect(self.screen, BG_CARD, left_rect, border_radius=8)
        pygame.draw.rect(self.screen, BORDER_CARD, left_rect, 1, border_radius=8)
        self.screen.blit(self.font_small_bold.render("ITEMIZED COINS LEDGER", True, TEAL), (left_rect.x + 14, left_rect.y + 10))

        ly = left_rect.y + 34
        for item in ledger.get("items", []):
            if ly > left_rect.bottom - 74:
                break
            c_val = int(item["coins"])
            col = GREEN if c_val >= 0 else RED
            lbl = self.font_small.render(f"{item['label']} (x{item['count']})", True, col)
            val = self.font_small_bold.render(f"{c_val:+d}", True, col)
            self.screen.blit(lbl, (left_rect.x + 14, ly))
            self.screen.blit(val, (left_rect.right - val.get_width() - 14, ly))
            ly += 20

        pygame.draw.line(self.screen, BORDER_CARD, (left_rect.x + 12, left_rect.bottom - 66), (left_rect.right - 12, left_rect.bottom - 66), 1)
        earned = int(ledger.get("earned", 0))
        lost = int(ledger.get("lost", 0))
        net = int(ledger.get("net", 0))
        self.screen.blit(self.font_small.render(f"Earned: +{earned}", True, GREEN), (left_rect.x + 14, left_rect.bottom - 58))
        self.screen.blit(self.font_small.render(f"Lost: -{lost}", True, RED), (left_rect.x + 160, left_rect.bottom - 58))
        net_col = GREEN if net >= 0 else RED
        self.screen.blit(self.font_med_bold.render(f"NET: {net:+d} coins", True, net_col), (left_rect.x + 14, left_rect.bottom - 34))

        # Right column: Run summary + scrollable per-day table
        right_rect = pygame.Rect(left_rect.right + 16, card.y + 108, card.right - 24 - (left_rect.right + 16), 290)
        pygame.draw.rect(self.screen, BG_CARD, right_rect, border_radius=8)
        pygame.draw.rect(self.screen, BORDER_CARD, right_rect, 1, border_radius=8)

        best_d = run_totals.get("best_day")
        best_str = f"Best Day: Day {best_d['day']} ({best_d['net']:+d})" if best_d else "Best Day: --"
        hdr_r = (
            f"Days: {run_totals['days_survived']}  |  "
            f"Rating: {run_totals['star_rating']:.1f}/5  |  {best_str}"
        )
        self.screen.blit(self.font_small_bold.render(hdr_r, True, TEAL), (right_rect.x + 14, right_rect.y + 10))

        # Table header
        ty = right_rect.y + 36
        cols = (("Day", 14), ("Earned", 68), ("Lost", 136), ("Net", 200), ("Served", 272), ("Angry", 344))
        for cname, cx_off in cols:
            self.screen.blit(self.font_tiny.render(cname, True, TEXT_MUTED), (right_rect.x + cx_off, ty))
        ty += 18
        pygame.draw.line(self.screen, BORDER_CARD, (right_rect.x + 10, ty), (right_rect.right - 10, ty), 1)
        ty += 6

        max_rows = 10
        start_i = max(0, min(scroll_offset, max(0, len(day_history) - max_rows)))
        for row in day_history[start_i : start_i + max_rows]:
            r_col = GREEN if row["net"] >= 0 else RED
            vals = (
                (f"D{row['day']}", 14, TEXT_LIGHT),
                (f"+{row['earned']}", 68, GREEN),
                (f"-{row['lost']}", 136, RED),
                (f"{row['net']:+d}", 200, r_col),
                (f"{row['served']}", 272, TEXT_LIGHT),
                (f"{row['angry_left']}", 344, AMBER if row["angry_left"] >= 4 else TEXT_LIGHT),
            )
            for txt_s, cx_off, c_s in vals:
                self.screen.blit(self.font_small.render(txt_s, True, c_s), (right_rect.x + cx_off, ty))
            ty += 21

        if len(day_history) > max_rows:
            sc_hint = self.font_tiny.render(
                f"Showing {start_i + 1}-{min(len(day_history), start_i + max_rows)} of {len(day_history)} (Scroll/Up/Down)",
                True,
                TEXT_MUTED,
            )
            self.screen.blit(sc_hint, (right_rect.x + 14, right_rect.bottom - 20))

        # Action buttons (>= 44px height)
        btn_specs = (
            ("play_again", "Play again (R)", TEAL, TEXT_DARK),
            ("watch_agent", "Watch agent (A)", BG_CARD, TEXT_LIGHT),
            ("main_menu", "Main menu (M)", BG_CARD, TEXT_LIGHT),
        )
        for key, lbl, bg, fg in btn_specs:
            rect = self.result_buttons[key]
            pygame.draw.rect(self.screen, bg, rect, border_radius=8)
            pygame.draw.rect(self.screen, TEAL if bg != TEAL else (160, 248, 228), rect, 2, border_radius=8)
            bt = self.font_small_bold.render(lbl, True, fg)
            self.screen.blit(bt, (rect.centerx - bt.get_width() // 2, rect.centery - bt.get_height() // 2))

        pygame.display.flip()

    def save_screenshot(self, path: str) -> None:
        pygame.image.save(self.screen, path)

    def close(self) -> None:
        pygame.quit()
