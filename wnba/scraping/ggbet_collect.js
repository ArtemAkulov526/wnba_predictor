// Collect player lines from a game page of a book that offers several lines per player.
// Read only: it clicks the players' market tab and nothing else, and stops reading at the
// bet slip. Run it in the page; it returns one compact line per player-stat, with the name
// as the site shows it, for wnba.scraping.multi_lines:
//     Name|STAT|line:over/under,line:over/under,...
// Over and under are paired by line value, since the page lists them separately.
// wnba.scraping.multi_lines.page_to_compact is this file's tested twin; keep them alike.
(async () => {
  const tab = [...document.querySelectorAll("a, button, [role=tab]")]
    .find((e) => e.innerText && e.innerText.trim() === "Гравці");
  if (!tab) return "NO PLAYER TAB: ask the owner for the live link of this game";
  tab.click();
  await new Promise((resolve) => setTimeout(resolve, 2500));

  const code = (title) => {
    const t = title.toLowerCase();
    if (t.includes("очок") && t.includes("передач") && t.includes("підбирань")) return "PRA";
    if (t.includes(" та ")) return null;              // other combos are not modelled
    if (t.includes("з-за дуги")) return "T";
    if (t.includes("підбирань")) return "R";
    if (t.includes("асистів") || t.includes("передач")) return "A";
    if (t.includes("очок")) return "P";
    return null;
  };

  let text = document.body.innerText;
  const from = text.indexOf("Гравець");
  if (from < 0) return "NO PLAYER MARKETS on this page";
  text = text.slice(from).split("КУПОН")[0];

  const lines = text.split("\n").map((l) => l.trim()).filter(Boolean);
  const out = [];
  let name = null, stat = null, overs = {}, unders = {};
  const flush = () => {
    if (!name || !stat) return;
    const pairs = Object.keys(overs).filter((k) => k in unders)
      .sort((a, b) => parseFloat(a) - parseFloat(b))
      .map((k) => `${k}:${overs[k]}/${unders[k]}`);
    if (pairs.length) out.push(`${name}|${stat}|${pairs.join(",")}`);
  };
  for (let i = 0; i < lines.length; i++) {
    const header = lines[i].match(/^Гравець\s+(.+?)\s+-\s+загальна кількість\s+(.+)$/);
    const price = lines[i].match(/^(Більше|Менше)\s+([\d.]+)$/);
    if (header) {
      flush();
      name = header[1];
      stat = code(header[2]);
      overs = {};
      unders = {};
    } else if (price && i + 1 < lines.length) {
      (price[1] === "Більше" ? overs : unders)[price[2]] = lines[i + 1];
      i++;
    }
  }
  flush();
  return out.join("\n");
})();
