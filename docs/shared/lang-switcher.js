(() => {
  const languageRoot = new URL('../', document.currentScript.src);
  const isChinese = document.documentElement.lang.startsWith('zh');
  const otherRoot = new URL(isChinese ? '../' : 'zh/', languageRoot);
  const page = location.pathname.slice(languageRoot.pathname.length);
  otherRoot.pathname += page;
  otherRoot.search = location.search;
  otherRoot.hash = location.hash;

  function addSwitcher() {
    const link = document.createElement('a');
    link.className = 'lang-switcher-fab';
    link.href = otherRoot.href;
    link.hreflang = isChinese ? 'en' : 'zh-CN';
    link.title = isChinese ? 'Switch to English' : '切换到中文';
    link.setAttribute('aria-label', link.title);
    link.innerHTML = '<i class="fa-solid fa-globe" aria-hidden="true"></i>' +
      '<span class="lang-switcher-label">' + (isChinese ? 'EN' : '中文') + '</span>';
    document.body.appendChild(link);
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', addSwitcher, { once: true });
  } else {
    addSwitcher();
  }
})();