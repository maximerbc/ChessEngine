import { test, expect } from "@playwright/test";

const checkpoint =
  "152e473119eeb5a0a1ea71aa9d12b13a8372d09b0b3ab196e34982fd950693c1";

test("residual CNN report has checkpoint-matched results on mobile", async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  const evidence = await (
    await page.request.get(
      "/research/cnn-generalization-20261126/evidence.json",
    )
  ).json();
  expect(evidence.final.winner_checkpoint_sha256).toBe(checkpoint);
  await page.goto("/research/cnn-generalization-20261126/index.html");
  await expect(
    page.getByRole("heading", { name: "Residual CNN move prediction" }),
  ).toBeVisible();
  const table = page.getByRole("table", { name: "Fresh final move agreement" });
  for (const metric of ["39.40%", "66.47%", "78.20%"])
    await expect(table).toContainText(metric);
  await expect(
    page.getByText(/not the earlier 800k-position playable CNN/),
  ).toBeVisible();
  const curves = page.getByRole("img");
  await expect(curves).toBeVisible();
  await expect
    .poll(() =>
      curves.evaluate(
        (img: HTMLImageElement) => img.complete && img.naturalWidth > 0,
      ),
    )
    .toBe(true);
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBe(true);
});

for (const color of ["White", "Black"]) {
  test(`real residual CNN plays against ${color} with its current evidence`, async ({
    page,
  }) => {
    test.skip(
      !process.env.RUN_CNN_LIVE_TESTS,
      "Requires the local manifest-v9 API.",
    );
    await page.goto("/?model=elite-policy");
    const catalogue = await (await page.request.get("/api/models")).json();
    expect(catalogue.default).toBe("supervised-1m");
    expect(
      catalogue.models.find((m: any) => m.id === "elite-policy").checkpoint_id,
    ).toBe(checkpoint);
    const response = page.waitForResponse("**/api/analyze");
    if (color === "Black") {
      await page.getByRole("button", { name: "Black", exact: true }).click();
    } else {
      await page
        .getByRole("button", { name: "e2 white pawn", exact: true })
        .click();
      await page.getByRole("button", { name: "e4", exact: true }).click();
    }
    const result = await (await response).json();
    expect(result.checkpoint_id).toBe(checkpoint);
    expect(result.probability_scope).toBe("represented-legal-moves");
    expect(result.search).toBeNull();
    await expect(
      page.getByText(`${color === "Black" ? 1 : 2} plies`, { exact: true }),
    ).toBeVisible();
    await expect(page.locator(".analysis-card")).toContainText(
      "Probabilities normalize over represented legal moves",
    );
    await expect(page.locator(".analysis-card .eval-track")).toHaveCount(0);
    await page.getByRole("button", { name: "Research", exact: true }).click();
    await expect(page.locator("body")).toContainText("39.40%");
  });
}

test("CNN vocabulary limitation stops retries and keeps saved moves", async ({
  page,
}) => {
  const manifest = await (
    await page.request.get("/models/manifest.json")
  ).json();
  await page.route("**/api/models", (route) =>
    route.fulfill({
      json: {
        default: "supervised-1m",
        models: manifest.models.map((m: any) => ({
          ...m,
          checkpoint_id: m.sha256,
          strategy: m.search.strategy,
        })),
      },
    }),
  );
  let requests = 0;
  await page.route("**/api/analyze", (route) => {
    requests++;
    return route.fulfill({
      status: 422,
      json: {
        detail: {
          code: "policy_vocabulary_miss",
          message: "This position has no legal move in the CNN training vocabulary.",
          model_id: "elite-policy",
        },
      },
    });
  });
  await page.goto("/?model=elite-policy&moves=e2e4");
  await expect(
    page.getByRole("alert").filter({ hasText: /vocabulary/ }),
  ).toBeVisible();
  await expect(page.getByText("1 plies", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Research", exact: true }).click();
  await page.getByRole("button", { name: "Demo", exact: true }).click();
  expect(requests).toBe(1);
  await expect(page).toHaveURL(/moves=e2e4/);
});
