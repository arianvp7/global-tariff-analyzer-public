// Applied before first paint so the page never flashes the wrong theme. Choice persists in localStorage.
(function () {
  var t = null;
  try { t = localStorage.getItem('gta-theme'); } catch (e) { /* storage blocked */ }
  if (t !== 'light' && t !== 'dark') t = window.matchMedia && window.matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark';
  document.documentElement.setAttribute('data-theme', t);
})();
