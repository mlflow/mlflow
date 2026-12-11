/** The backend has no escape sequence in filter values, so a value with a single quote goes in double quotes. */
const quoteMCPServerFilterValue = (value: string) =>
  value.includes("'") && !value.includes('"') ? `"${value}"` : `'${value}'`;

/** Without versions, it also matches links that carry no version. */
export const buildMCPServerTraceFilter = ({
  serverName,
  versions,
}: {
  serverName: string;
  versions?: string[];
}): string => {
  const clauses = [`mcp_server = ${quoteMCPServerFilterValue(serverName)}`];
  if (versions?.length === 1) {
    clauses.push(`mcp_server.version = ${quoteMCPServerFilterValue(versions[0])}`);
  } else if (versions && versions.length > 1) {
    clauses.push(`mcp_server.version IN (${versions.map(quoteMCPServerFilterValue).join(', ')})`);
  }
  return clauses.join(' AND ');
};
