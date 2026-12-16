// Fallback konfigurasi bila frontend di-host sebagai file statis (Netlify, GitHub Pages, dst.).
// Saat disajikan oleh backend, rute /config.js di server menimpa file ini dengan nilai dari environment.
window.APP_CONFIG = window.APP_CONFIG || { apiBase: "", maxUploadMb: 60 };
