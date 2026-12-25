import { useId } from 'react';
import { cn } from '@/lib/cn';

export interface BrandEmblemProps {
  size?: number;
  className?: string;
  showWordmark?: boolean;
  collapsed?: boolean;
}

export function BrandEmblem({ size = 36, className, showWordmark = false, collapsed = false }: BrandEmblemProps) {
  const id = useId();
  const facets = [['#8ceac0', '#009774', '#00523e'], ['#b8f7d7', '#47c49c', '#008468'], ['#ffefae', '#d9ac46', '#91691c']];
  return (
    <span className={cn('brand-lockup', className)}>
      <svg width={size} height={size} viewBox="0 0 52 52" aria-hidden="true" fill="none">
        <defs>
          {facets.map(([a, b, c], i) => (
            <linearGradient key={i} id={id + i} x1="0" x2="0.74" y1="0" y2="1">
              <stop offset="0" stopColor={a}/><stop offset=".55" stopColor={b}/><stop offset="1" stopColor={c}/>
            </linearGradient>
          ))}
        </defs>
        <path d="M1 46 18 25v16l-5 5Z" fill={`url(#${id}0)`}/>
        <path d="M20 46V22l14-9v27l-7 6Z" fill={`url(#${id}1)`}/>
        <path d="M36 42V12L50 1v31Z" fill={`url(#${id}2)`}/>
        <path d="m20 46 14-33v27l-7 6ZM36 42 50 1v31Z" fill="#fff" fillOpacity=".2"/>
      </svg>
      {showWordmark && !collapsed && (
        <span className="brand-copy"><strong>曜金智投</strong><span>AURELIA WEALTH</span></span>
      )}
    </span>
  );
}
