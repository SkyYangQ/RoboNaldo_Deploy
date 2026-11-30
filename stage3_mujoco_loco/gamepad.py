"""Xbox input through SDL semantic buttons, including reconnect handling."""
import os
import numpy as np


class Xbox:
    """SDL's semantic mapping handles USB/Bluetooth button-index differences."""
    def __init__(self):
        os.environ.setdefault('SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS', '1')
        import pygame
        from pygame._sdl2 import controller
        self.pg, self.api = pygame, controller
        pygame.display.init()
        controller.init()
        self.pad = None
        self.previous = set()
        self.axes_ready = False

    def poll(self):
        self.pg.event.pump()
        self.api.update()
        if self.pad is not None and not self.pad.attached():
            print('Xbox disconnected: paused.', flush=True)
            self.pad.quit()
            self.pad = None
            self.previous.clear()
            self.axes_ready = False
        if self.pad is None:
            for i in range(self.api.get_count()):
                if self.api.is_controller(i):
                    self.pad = self.api.Controller(i)
                    print(f'Xbox connected: {self.pad.name}', flush=True)
                    # Ignore held buttons when connecting.
                    self.previous = {b for b in range(15) if self.pad.get_button(b)}
                    break
        if self.pad is None:
            return set(), np.zeros(3), False
        buttons = {b for b in range(15) if self.pad.get_button(b)}
        pressed, self.previous = buttons-self.previous, buttons
        axes = np.array([self.pad.get_axis(0), self.pad.get_axis(1), self.pad.get_axis(2)])/32768.
        # Some drivers report full deflection until the first real stick event.
        if np.all(np.abs(axes) < .18):
            self.axes_ready = True
        if not self.axes_ready:
            axes[:] = 0
        axes[np.abs(axes) < .18] = 0
        return pressed, axes, True

