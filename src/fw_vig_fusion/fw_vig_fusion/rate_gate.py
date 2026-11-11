"""Timestamp-only message selection. No estimator, retiming, interpolation or queue."""
from fractions import Fraction
import math


class StampRateGate:
    def __init__(self, frequency_hz, source_frequency_hz=0.):
        for value in (frequency_hz, source_frequency_hz):
            if not math.isfinite(value) or value < 0:raise ValueError('Rates must be finite and non-negative')
        self.passthrough = frequency_hz == 0 or source_frequency_hz > 0 and frequency_hz >= source_frequency_hz
        rate = Fraction(str(frequency_hz))
        self.numerator = rate.numerator
        self.denominator_ns = rate.denominator * 1_000_000_000
        self.reset()

    def reset(self):
        self.anchor_ns = self.last_ns = None
        self.slot = 0

    def accept(self, stamp_ns):
        if not isinstance(stamp_ns, int):raise ValueError('Timestamp must be integer nanoseconds')
        if self.passthrough:return True # Identity includes original duplicates/order.
        if self.last_ns is not None and stamp_ns < self.last_ns:self.reset()
        self.last_ns = stamp_ns
        if self.anchor_ns is None:self.anchor_ns = stamp_ns
        elapsed = (stamp_ns-self.anchor_ns)*self.numerator
        if elapsed < self.slot*self.denominator_ns:return False
        self.slot = elapsed//self.denominator_ns+1 # Skip empty slots; never catch-up or repeat.
        return True
