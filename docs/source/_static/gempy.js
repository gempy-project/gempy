// Right-align only the table cells that hold a number; text stays left-aligned.
document.addEventListener('DOMContentLoaded', () => {
  const num = /^[\s(]*[-+−]?[\d.,]+(e[-+]?\d+)?\s*(%|m|kt|t|s|m3|m³)?[\s)]*$/i;
  for (const td of document.querySelectorAll('table.dataframe td')) {
    if (num.test(td.textContent.trim())) td.classList.add('gp-num');
  }
});
