import { afterEach, describe, expect, it, vi } from "vitest";
import { api, ApiError } from "@/lib/api";

const respond = (status: number, body: unknown) =>
  vi.fn(async () => new Response(body === undefined ? null : JSON.stringify(body), { status }));

afterEach(() => vi.unstubAllGlobals());

describe("api()", () => {
  it("sends JSON with credentials and returns the parsed body", async () => {
    const fetchMock = respond(200, { ok: true });
    vi.stubGlobal("fetch", fetchMock);
    await expect(api("/projects", { method: "POST", json: { name: "Gym" } })).resolves.toEqual({ ok: true });
    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("/api/v1/projects");
    expect(init.credentials).toBe("include");
    expect(init.body).toBe(JSON.stringify({ name: "Gym" }));
    expect((init.headers as Record<string, string>)["Content-Type"]).toBe("application/json");
  });

  it("returns undefined for 204", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response(null, { status: 204 })));
    await expect(api("/auth/logout", { method: "POST" })).resolves.toBeUndefined();
  });

  it("turns FastAPI validation errors into field messages", async () => {
    vi.stubGlobal("fetch", respond(422, { detail: "Validation failed", errors: [{ field: "email", message: "invalid" }] }));
    const err = (await api("/auth/signup", { method: "POST", json: {} }).catch((e: unknown) => e)) as ApiError;
    expect(err).toBeInstanceOf(ApiError);
    expect(err.status).toBe(422);
    expect(err.message).toBe("Validation failed");
    expect(err.fields).toEqual([{ field: "email", message: "invalid" }]);
  });

  it("explains rate limits and upstream failures in plain words", async () => {
    vi.stubGlobal("fetch", respond(429, { detail: "Too many attempts. Try again in 30 seconds." }));
    await expect(api("/auth/login", { method: "POST", json: {} })).rejects.toThrow(/Try again in 30 seconds/);
    vi.stubGlobal("fetch", respond(502, null));
    await expect(api("/projects/1/market")).rejects.toThrow(/data provider is not responding/);
  });

  it("reports a network failure as status 0", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => { throw new TypeError("Failed to fetch"); }));
    const err = (await api("/auth/me").catch((e: unknown) => e)) as ApiError;
    expect(err.status).toBe(0);
  });
});
