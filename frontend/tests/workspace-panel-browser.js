import assert from 'node:assert/strict';
import { freezeDevelopmentModules, launchSoftwareBrowser } from './browser-support.js';

const base = process.env.ENGINE_URL || 'http://127.0.0.1:5180';
const browser = await launchSoftwareBrowser();
try {
  const page = await browser.newPage({ viewport: { width: 1366, height: 768 } });
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await freezeDevelopmentModules(page);
  // Exercise the actual panel markup/controller without models, GPU work or catalogue writes.
  await page.route('**/src/main.js*', (route) => route.fulfill({
    contentType: 'application/javascript',
    body: `
      import { setupWorkspacePanel } from '/src/hud/workspacePanel.js';
      window.__panel = setupWorkspacePanel();
      document.getElementById('active-scene-name').textContent = 'Panel interaction fixture';
      document.getElementById('active-scene-sub').textContent = 'AGL / original source data';
    `,
  }));
  await page.goto(base, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => Boolean(window.__panel));
  const selected = async (name) => {
    for (const tab of ['scene', 'view', 'analysis']) {
      assert.equal(await page.locator(`#panel-tab-${tab}`).getAttribute('aria-selected'), String(tab === name));
      assert.equal(await page.locator(`#panel-${tab}`).isVisible(), tab === name);
    }
  };
  const insideScreen = async (selector) => {
    const rect = await page.locator(selector).boundingBox();
    const viewport = page.viewportSize();
    assert.ok(rect && rect.x >= 0 && rect.y >= 0 && rect.x + rect.width <= viewport.width &&
      rect.y + rect.height <= viewport.height, `${selector} is clipped`);
  };
  await selected('view');
  await insideScreen('#layer-prediction');
  await insideScreen('#btn-drone-flight');
  await insideScreen('#btn-import-image');
  assert.equal(await page.locator('#header-inspection').isVisible(), false);

  await page.locator('#panel-tab-view').focus();
  await page.keyboard.press('ArrowRight');
  await selected('analysis');
  assert.equal(await page.evaluate(() => document.activeElement.id), 'panel-tab-analysis');
  await page.keyboard.press('Home');
  await selected('scene');
  await page.locator('#height-gsd').fill('0.6');
  await page.click('#panel-tab-view');
  await page.click('#btn-import-image');
  await selected('scene');
  assert.equal(await page.locator('#height-gsd').inputValue(), '0.6');
  assert.equal(await page.evaluate(() => document.activeElement.id), 'upload-dropzone');
  await page.locator('#height-input-details > summary').click();
  assert.equal(await page.locator('#height-file-input').isVisible(), true);
  await page.click('#panel-tab-view');

  await page.click('#btn-close-panel');
  assert.equal(await page.locator('#workspace-panel').isVisible(), false);
  assert.equal(await page.locator('#btn-toggle-panel').getAttribute('aria-expanded'), 'false');
  assert.equal(await page.evaluate(() => document.activeElement.id), 'btn-toggle-panel');
  assert.equal(await page.locator('.viewport-center').evaluate((node) => node.clientWidth), 1366);
  assert.equal(await page.locator('#transectDrawer').evaluate((node) => node.getBoundingClientRect().left), 0);
  await page.click('#btn-toggle-panel');
  await selected('view');

  for (const width of [390, 320]) {
    await page.setViewportSize({ width, height: 844 });
    await page.waitForFunction(() => document.getElementById('workspace-panel').hidden);
    assert.equal(await page.locator('.viewport-center').evaluate((node) => node.clientWidth), width);
    assert.equal(await page.locator('.top-bar').evaluate((node) => node.scrollWidth), width);
    await insideScreen('#btn-import-image');
    await page.click('#btn-toggle-panel');
    assert.equal(await page.locator('#workspace-panel').getAttribute('role'), 'dialog');
    assert.equal(await page.locator('.viewport-center').evaluate((node) => node.inert), true);
    assert.equal(await page.locator('.top-bar').evaluate((node) => node.inert), true);
    assert.equal(await page.locator('#panel-backdrop').isVisible(), true);
    await page.locator('#btn-close-panel').focus();
    await page.keyboard.press('Shift+Tab');
    assert.equal(await page.evaluate(() => document.activeElement.textContent.trim()), 'Rendering options');
    await page.keyboard.press('Tab');
    assert.equal(await page.evaluate(() => document.activeElement.id), 'btn-close-panel');
    await page.keyboard.press('Escape');
    assert.equal(await page.locator('#workspace-panel').isVisible(), false);
    assert.equal(await page.locator('.top-bar').evaluate((node) => node.inert), false);
    assert.equal(await page.evaluate(() => document.activeElement.id), 'btn-toggle-panel');
    await page.click('#btn-toggle-panel');
    await page.mouse.click(width - 8, 160);
    assert.equal(await page.locator('#workspace-panel').isVisible(), false);
  }

  await page.click('#btn-import-image');
  await selected('scene');
  assert.equal(await page.locator('#height-gsd').inputValue(), '0.6');
  await page.keyboard.press('Escape');
  await page.setViewportSize({ width: 1366, height: 768 });
  await page.waitForFunction(() => !document.getElementById('workspace-panel').hidden);
  await selected('scene');
  await page.locator('#active-scene-name').evaluate((node) => {
    node.textContent = 'Very long georeferenced source filename '.repeat(10);
  });
  await insideScreen('#btn-close-panel');
  assert.ok(await page.locator('#active-scene-name').evaluate((node) => node.clientHeight < 40));

  await page.click('#btn-close-panel');
  await page.setViewportSize({ width: 390, height: 844 });
  await page.click('#btn-toggle-panel');
  await page.setViewportSize({ width: 1366, height: 768 });
  await page.waitForFunction(() => document.getElementById('workspace-panel').hidden);
  assert.equal(await page.locator('.viewport-center').evaluate((node) => node.inert), false);

  await page.setViewportSize({ width: 390, height: 844 });
  await page.click('#btn-toggle-panel');
  await page.evaluate(() => window.__panel.dispose());
  assert.equal(await page.locator('#workspace-panel').isVisible(), false);
  assert.equal(await page.locator('#panel-backdrop').isVisible(), false);
  assert.equal(await page.locator('.top-bar').evaluate((node) => node.inert), false);
  await page.click('#btn-toggle-panel');
  assert.equal(await page.locator('#workspace-panel').isVisible(), false);
  assert.deepEqual(errors, []);
  console.log('Panel tabs, input preservation, focus, drawer dismissal, narrow layouts and disposal passed');
} finally {
  await browser.close();
}
