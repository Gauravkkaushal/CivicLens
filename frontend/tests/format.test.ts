import { describe, expect, it, vi } from "vitest";
import { ago, money, num, pct, signed } from "@/lib/format";

describe("money", () => {
  it("formats rupees with Indian grouping", () => {
    expect(money(1234567)).toBe("₹12,34,567");
    expect(money(42.5)).toBe("₹42.5");
  });
  it("compacts lakhs and crores when asked", () => {
    expect(money(250000, { compact: true })).toBe("₹2.50 L");
    expect(money(31500000, { compact: true })).toBe("₹3.15 Cr");
  });
  it("uses a real minus sign and an optional plus", () => {
    expect(money(-500)).toBe("−₹500");
    expect(money(500, { sign: true })).toBe("+₹500");
  });
  it("shows a dash for missing values", () => {
    expect(money(null)).toBe("—");
    expect(money(Number.NaN)).toBe("—");
  });
});

describe("num / pct / signed", () => {
  it("formats plain numbers", () => {
    expect(num(1500.456, 1)).toBe("1,500.5");
    expect(num(undefined)).toBe("—");
  });
  it("formats fractions as percentages", () => {
    expect(pct(0.256)).toBe("26%");
    expect(pct(0.256, 1)).toBe("25.6%");
  });
  it("signs deltas", () => {
    expect(signed(12)).toBe("+12");
    expect(signed(-12)).toBe("−12");
    expect(signed(0)).toBe("0");
  });
});

describe("ago", () => {
  it("describes elapsed time", () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date("2026-12-03T12:00:00Z"));
    expect(ago("2026-12-03T11:59:30Z")).toBe("just now");
    expect(ago("2026-12-03T11:30:00Z")).toBe("30 min ago");
    expect(ago("2026-12-03T09:00:00Z")).toBe("3 h ago");
    expect(ago("2026-11-30T12:00:00Z")).toBe("3 d ago");
    expect(ago(null)).toBe("—");
    vi.useRealTimers();
  });
});
