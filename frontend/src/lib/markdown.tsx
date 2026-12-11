import type { ReactNode } from "react";

/**
 * Tiny, safe Markdown renderer for chat answers: headings, bullet and numbered
 * lists, paragraphs, **bold**, _italic_ and `code`. Builds React elements only
 * (no HTML injection), so model output can never run script in the page.
 */

const INLINE = /(\*\*[^*\n]+\*\*|`[^`\n]+`|(?<![A-Za-z0-9])_[^_\n]+_(?![A-Za-z0-9]))/g;

function renderInline(text: string, keyPrefix: string): ReactNode[] {
  return text.split(INLINE).map((part, i) => {
    const key = `${keyPrefix}-${i}`;
    if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
      return (
        <strong key={key} className="font-semibold text-ink">
          {part.slice(2, -2)}
        </strong>
      );
    }
    if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
      return (
        <code
          key={key}
          className="rounded-md bg-mist px-1.5 py-0.5 font-mono text-[0.85em] text-ink"
        >
          {part.slice(1, -1)}
        </code>
      );
    }
    if (part.startsWith("_") && part.endsWith("_") && part.length > 2) {
      return (
        <em key={key} className="italic text-ink-soft">
          {part.slice(1, -1)}
        </em>
      );
    }
    return part;
  });
}

type Block =
  | { kind: "h"; level: number; text: string }
  | { kind: "ul" | "ol"; items: string[] }
  | { kind: "p"; lines: string[] };

function parseBlocks(source: string): Block[] {
  const blocks: Block[] = [];
  const lines = source.replace(/\r\n/g, "\n").split("\n");

  for (const raw of lines) {
    const line = raw.trimEnd();
    const last = blocks[blocks.length - 1];

    if (!line.trim()) {
      blocks.push({ kind: "p", lines: [] });
      continue;
    }

    const heading = line.match(/^(#{1,4})\s+(.*)$/);
    if (heading) {
      blocks.push({ kind: "h", level: heading[1].length, text: heading[2] });
      continue;
    }

    const bullet = line.match(/^\s*[-*•]\s+(.*)$/);
    if (bullet) {
      if (last && last.kind === "ul") last.items.push(bullet[1]);
      else blocks.push({ kind: "ul", items: [bullet[1]] });
      continue;
    }

    const numbered = line.match(/^\s*\d+[.)]\s+(.*)$/);
    if (numbered) {
      if (last && last.kind === "ol") last.items.push(numbered[1]);
      else blocks.push({ kind: "ol", items: [numbered[1]] });
      continue;
    }

    if (last && last.kind === "p") last.lines.push(line);
    else blocks.push({ kind: "p", lines: [line] });
  }

  return blocks.filter((b) => !(b.kind === "p" && b.lines.length === 0));
}

export function Markdown({ text }: { text: string }) {
  const blocks = parseBlocks(text);
  return (
    <div className="space-y-2.5">
      {blocks.map((block, bi) => {
        const key = `b${bi}`;
        if (block.kind === "h") {
          return (
            <p key={key} className="text-[15px] font-semibold text-ink">
              {renderInline(block.text, key)}
            </p>
          );
        }
        if (block.kind === "ul" || block.kind === "ol") {
          const ListTag = block.kind === "ul" ? "ul" : "ol";
          return (
            <ListTag
              key={key}
              className={`space-y-1.5 pl-5 ${
                block.kind === "ul"
                  ? "list-disc marker:text-forest"
                  : "list-decimal marker:font-semibold marker:text-forest"
              }`}
            >
              {block.items.map((item, ii) => (
                <li key={`${key}-${ii}`} className="pl-1">
                  {renderInline(item, `${key}-${ii}`)}
                </li>
              ))}
            </ListTag>
          );
        }
        if (block.kind !== "p") return null;
        return (
          <p key={key}>
            {block.lines.map((line, li) => (
              <span key={`${key}-${li}`}>
                {li > 0 && <br />}
                {renderInline(line, `${key}-${li}`)}
              </span>
            ))}
          </p>
        );
      })}
    </div>
  );
}
