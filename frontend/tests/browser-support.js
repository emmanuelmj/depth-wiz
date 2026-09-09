import { chromium } from 'playwright';
import { writeFile } from 'node:fs/promises';

export async function freezeDevelopmentModules(page) {
  // Keep each capture on one module graph while a development server is running.
  await page.routeWebSocket('**', (client) => {
    const server = client.connectToServer();
    server.onMessage((message) => {
      if (typeof message === 'string' && message.startsWith('{')) {
        const packet = JSON.parse(message);
        if (packet.type === 'full-reload' || packet.type === 'update') return;
      }
      client.send(message);
    });
  });
}

export async function captureScene(page, path, { canvasOnly = false } = {}) {
  if (!canvasOnly) return page.screenshot({ path, timeout: 30000 });
  const image = await page.evaluate(() => {
    const app = window.__depthwizard;
    app.renderer.render(app.scene, app.camera);
    return app.renderer.domElement.toDataURL('image/png');
  });
  await writeFile(path, Buffer.from(image.split(',')[1], 'base64'));
}

export async function launchSoftwareBrowser() {
  return chromium.launch({
    headless: true,
    args: [
      '--enable-unsafe-webgpu',
      '--enable-features=Vulkan,WebGPU,VulkanFromANGLE,DefaultANGLEVulkan',
      '--use-webgpu-adapter=swiftshader', '--use-angle=swiftshader',
      '--ignore-gpu-blocklist', '--disable-gpu-sandbox', '--no-sandbox',
      '--disable-dev-shm-usage', '--js-flags=--expose-gc',
    ],
  });
}
