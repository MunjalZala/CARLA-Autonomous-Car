"""Top-down drawing of our car for the LiDAR view (drawn to the car's real size).

Drawn at 4x resolution and scaled down, so the edges stay smooth.
"""
import pygame

BODY = (28, 30, 34)             # obsidian black paint
BODY_EDGE = (120, 125, 135)     # light catching the body edge
GLASS = (70, 95, 125)
WHEEL = (10, 10, 10)
HEADLIGHT = (255, 245, 210)
TAILLIGHT = (220, 30, 30)


def make_car_sprite(length_px, width_px, ss=4):
    """Car pointing UP (front at the top). Returns a pygame Surface with transparency."""
    L, W = max(int(length_px * ss), 8 * ss), max(int(width_px * ss), 4 * ss)
    pad = int(0.12 * W)                               # room for wheels and mirrors
    s = pygame.Surface((W + 2 * pad, L), pygame.SRCALPHA)
    x0 = pad

    # wheels (peek out at the sides)
    wl, ww = int(0.17 * L), int(0.14 * W)
    for cy in (int(0.19 * L), int(0.78 * L)):
        for cx in (x0 - ww // 2, x0 + W - ww // 2):
            pygame.draw.rect(s, WHEEL, (cx, cy - wl // 2, ww, wl), border_radius=ww // 3)

    # body: long bonnet, rounded corners
    pygame.draw.rect(s, BODY, (x0, 0, W, L), border_radius=int(0.28 * W))
    pygame.draw.rect(s, BODY_EDGE, (x0, 0, W, L), width=max(ss, 2), border_radius=int(0.28 * W))

    # glasshouse: windscreen, roof, rear window
    inset = int(0.13 * W)
    ws_top, ws_bot = int(0.30 * L), int(0.42 * L)
    rear_top, rear_bot = int(0.70 * L), int(0.80 * L)
    pygame.draw.polygon(s, GLASS, [(x0 + inset + int(0.06 * W), ws_top), (x0 + W - inset - int(0.06 * W), ws_top),
                                   (x0 + W - inset, ws_bot), (x0 + inset, ws_bot)])
    pygame.draw.rect(s, BODY, (x0 + inset, ws_bot, W - 2 * inset, rear_top - ws_bot), border_radius=int(0.1 * W))
    pygame.draw.rect(s, (45, 48, 54), (x0 + inset + ss, ws_bot + ss, W - 2 * inset - 2 * ss,
                                       rear_top - ws_bot - 2 * ss), border_radius=int(0.08 * W))   # roof
    pygame.draw.polygon(s, GLASS, [(x0 + inset, rear_top), (x0 + W - inset, rear_top),
                                   (x0 + W - inset - int(0.07 * W), rear_bot), (x0 + inset + int(0.07 * W), rear_bot)])
    # side windows
    pygame.draw.line(s, GLASS, (x0 + inset - ss, ws_bot), (x0 + inset - ss, rear_top), max(ss, 2))
    pygame.draw.line(s, GLASS, (x0 + W - inset + ss, ws_bot), (x0 + W - inset + ss, rear_top), max(ss, 2))

    # mirrors
    my = int(0.40 * L)
    pygame.draw.ellipse(s, BODY, (x0 - pad, my, pad + ss, int(0.05 * L)))
    pygame.draw.ellipse(s, BODY, (x0 + W - ss, my, pad + ss, int(0.05 * L)))

    # lights
    hl_w, hl_h = int(0.26 * W), int(0.035 * L)
    for hx in (x0 + int(0.08 * W), x0 + W - int(0.08 * W) - hl_w):
        pygame.draw.rect(s, HEADLIGHT, (hx, int(0.012 * L), hl_w, hl_h), border_radius=hl_h // 2)
        pygame.draw.rect(s, TAILLIGHT, (hx, L - int(0.012 * L) - hl_h, hl_w, hl_h), border_radius=hl_h // 2)

    # bonnet crease lines
    for fx in (0.35, 0.65):
        pygame.draw.line(s, BODY_EDGE, (x0 + int(fx * W), int(0.07 * L)), (x0 + int(fx * W), int(0.27 * L)), max(ss // 2, 1))

    out_w = max(int((W + 2 * pad) / ss), 3)
    return pygame.transform.smoothscale(s, (out_w, max(int(L / ss), 3)))
