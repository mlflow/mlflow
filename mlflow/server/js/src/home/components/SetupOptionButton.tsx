import type { ReactNode } from 'react';
import { useDesignSystemTheme } from '@databricks/design-system';

interface Props {
  selected: boolean;
  onSelect: () => void;
  componentId: string;
  logo?: string;
  selectedLogo?: string;
  children: ReactNode;
}

export function SetupOptionButton({ selected, onSelect, componentId, logo, selectedLogo, children }: Props) {
  const { theme } = useDesignSystemTheme();
  const src = (selected || theme.isDarkMode) && selectedLogo ? selectedLogo : logo;
  return (
    <button
      type="button"
      onClick={onSelect}
      data-component-id={componentId}
      aria-pressed={selected}
      css={{
        border: 0,
        borderRadius: theme.borders.borderRadiusSm,
        padding: `${theme.spacing.sm}px ${theme.spacing.md}px`,
        textAlign: 'left',
        cursor: 'pointer',
        backgroundColor: selected ? theme.colors.actionPrimaryBackgroundDefault : theme.colors.backgroundSecondary,
        color: selected ? theme.colors.actionPrimaryTextDefault : theme.colors.textPrimary,
        transition: 'background 150ms ease',
        display: 'flex',
        alignItems: 'center',
        gap: theme.spacing.sm,
        '&:hover': {
          backgroundColor: selected
            ? theme.colors.actionPrimaryBackgroundHover
            : theme.colors.actionDefaultBackgroundHover,
        },
        '&:focus-visible': { outline: `2px solid ${theme.colors.actionPrimaryBackgroundHover}`, outlineOffset: 2 },
      }}
    >
      {src && <img src={src} width={28} height={28} alt="" aria-hidden css={{ display: 'block' }} />}
      {children}
    </button>
  );
}
