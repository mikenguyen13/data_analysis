-- Repairs the EPUB, and only the EPUB (see bookdown::epub_book in _output.yml).
--
-- 1. bookdown writes \@ref() as raw HTML, <a href="#sec-x">12</a>. Pandoc splits
--    an EPUB into one file per chapter and repoints its own links to the right
--    file, but it leaves raw HTML alone, so a reference to another chapter went
--    nowhere. Turning the raw anchor into a real link lets pandoc repoint it.
-- 2. EPUB pages are XML, where a comment may not contain "--". Comments carry
--    nothing for a reader, so they are dropped.
-- 3. XML also needs <br /> and <col /> rather than <br> and <col>.
-- 4. Captions styled by kableExtra keep a literal "(#tab:label)" after the number.
-- 5. Equations numbered by hand with \tag{} lose the number in MathML.

local function html(el)
  return el.format:match("^html") ~= nil
end

local function clean(text)
  text = text:gsub("<!%-%-.-%-%->", "")
  text = text:gsub("<(col%s[^>]*[^/])>", "<%1 />"):gsub("<col>", "<col />")
  return (text:gsub("<br%s*>", "<br />"))
end

local function fix_inlines(inlines)
  local out, i = pandoc.List(), 1
  local labels = {}
  while i <= #inlines do
    local el = inlines[i]
    local id = el.t == "RawInline" and html(el) and el.text:match('^<a href="#([^"]+)">$')
    local close
    if id then
      for j = i + 1, #inlines do
        local e = inlines[j]
        if e.t == "RawInline" and html(e) and e.text == "</a>" then close = j break end
      end
    end
    if close then
      local text = pandoc.List()
      for j = i + 1, close - 1 do text:insert(inlines[j]) end
      out:insert(pandoc.Link(text, "#" .. id))
      i = close
    elseif el.t == "RawInline" and html(el) then
      el.text = clean(el.text)
      if el.text ~= "" then out:insert(el) end
    elseif el.t == "Span" and el.identifier:match("^tab:") then
      labels[el.identifier] = true
      out:insert(el)
    elseif el.t == "Str" and labels[el.text:match("^%(#(tab:[^)]+)%)") or ""] then
      el.text = el.text:gsub("^%(#tab:[^)]+%)", "")
      if el.text ~= "" then out:insert(el) end
    else
      out:insert(el)
    end
    i = i + 1
  end
  return out
end

-- texmath reads \tag{5} and then leaves the number out of the MathML.
local function keep_tag(text)
  return (text:gsub("\\tag(%b{})", function(n)
    return "\\qquad\\text{(" .. n:sub(2, -2) .. ")}"
  end))
end

return {
  {
    Math = function(el)
      el.text = keep_tag(el.text)
      return el
    end,
    Inlines = fix_inlines,
    RawBlock = function(el)
      if html(el) then
        el.text = clean(el.text)
        if el.text:match("^%s*$") then return {} end
        return el
      end
    end,
  },
}
