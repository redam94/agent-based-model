import { describe, expect, it } from "vitest";

import { computeFakeClass } from "./SupportDistanceBadge";

describe("computeFakeClass (scenario gating stand-in)", () => {
  it("in-sample below 10% overage", () => {
    expect(computeFakeClass(1.0)).toBe("in_sample");
    expect(computeFakeClass(1.05)).toBe("in_sample");
  });

  it("interpolation between 10% and 50% overage", () => {
    expect(computeFakeClass(1.2)).toBe("interpolation");
    expect(computeFakeClass(1.49)).toBe("interpolation");
  });

  it("extrapolation beyond 50% overage -- must force acknowledge", () => {
    expect(computeFakeClass(1.6)).toBe("extrapolation");
    expect(computeFakeClass(3.0)).toBe("extrapolation");
  });
});
