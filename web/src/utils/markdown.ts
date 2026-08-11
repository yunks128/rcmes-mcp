/**
 * Simple markdown to HTML formatter with table support
 */
export function formatMarkdown(text: string): string {
  const lines = text.split('\n');
  const result: string[] = [];
  let inTable = false;
  let tableRows: string[] = [];

  for (const line of lines) {
    if (line.trim().startsWith('|') && line.trim().endsWith('|')) {
      if (!inTable) {
        inTable = true;
        tableRows = [];
      }
      if (!line.match(/^\|[\s\-:|]+\|$/)) {
        const cells = line.split('|').filter(Boolean);
        if (tableRows.length === 0) {
          tableRows.push(`<tr>${cells.map(c => `<th>${c.trim()}</th>`).join('')}</tr>`);
        } else {
          tableRows.push(`<tr>${cells.map(c => `<td>${c.trim()}</td>`).join('')}</tr>`);
        }
      }
    } else {
      if (inTable) {
        result.push(`<table class="stats-table">${tableRows.join('')}</table>`);
        inTable = false;
        tableRows = [];
      }
      result.push(line);
    }
  }

  if (inTable && tableRows.length > 0) {
    result.push(`<table class="stats-table">${tableRows.join('')}</table>`);
  }

  return result.join('\n')
    // Headings first, longest marker first: a /## / pattern matches the tail of
    // '### Foo' and leaves a stray '#' behind.
    .replace(/^#{3,6} (.*?)$/gm, '<h3>$1</h3>')
    .replace(/^## (.*?)$/gm, '<h3>$1</h3>')
    // Images before links, or '![alt](url)' renders as a literal '!' followed
    // by a link — visible throughout as '!Time Series'.
    .replace(/!\[([^\]]*)\]\(([^)]+)\)/g,
      (_m, alt, url) => `<img src="${url}" alt="${alt}" class="chat-img" />`)
    .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
    // Markdown links: [text](url) → clickable <a> tags
    .replace(/\[([^\]]+)\]\(([^)]+)\)/g, (_match, text, url) => {
      // For download links, add download attribute
      if (url.includes('/api/downloads/')) {
        // Resolve against the real origin rather than emitting a relative href.
        // The chat HTML is injected, and where the document's base URI is not
        // a plain http(s) origin the browser resolves '/api/...' to something
        // like 'sandbox:/api/...' — the button renders, points nowhere, and the
        // download attribute is ignored because the target is not same-origin.
        const abs = url.startsWith('http')
          ? url
          : `${window.location.origin}${url.startsWith('/') ? '' : '/'}${url}`;
        return `<a href="${abs}" class="download-link" download="${text}" ` +
               `target="_self" rel="noopener">${text}</a>`;
      }
      return `<a href="${url}" target="_blank" rel="noopener">${text}</a>`;
    })
    .replace(/`(.*?)`/g, '<code>$1</code>')
    .replace(/\n/g, '<br />');
}
