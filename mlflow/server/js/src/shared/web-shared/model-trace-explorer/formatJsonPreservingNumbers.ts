// Format whitespace only: parsing and re-stringifying would round valid int64 request controls.
export const formatJsonPreservingNumbers = (text: string): string => {
  JSON.parse(text);
  const tokens = text.match(/"(?:\\.|[^"\\])*"|[^\s{}[\],:]+|[{}[\],:]/g) ?? [];
  let indent = 0;
  let output = '';
  const newline = () => `\n${'  '.repeat(indent)}`;
  for (const [index, token] of tokens.entries()) {
    const previous = tokens[index - 1];
    if (token === '{' || token === '[') {
      output += token;
      indent += 1;
      if (tokens[index + 1] !== (token === '{' ? '}' : ']')) output += newline();
    } else if (token === '}' || token === ']') {
      indent -= 1;
      if (previous !== (token === '}' ? '{' : '[')) output += newline();
      output += token;
    } else if (token === ',') output += `,${newline()}`;
    else if (token === ':') output += ': ';
    else output += token;
  }
  return output;
};
