import emblem from '@/assets/aurelia.svg';
import { cn } from '@/lib/cn';

export interface BrandEmblemProps {
  size?: number;
  className?: string;
  showWordmark?: boolean;
  collapsed?: boolean;
}

export function BrandEmblem({ size = 36, className, showWordmark = false, collapsed = false }: BrandEmblemProps) {
  return (
    <span className={cn('brand-lockup', className)}>
      <img src={emblem} width={size} height={size} alt="" />
      {showWordmark && !collapsed && (
        <span className="brand-copy"><strong>曜金智投</strong><span>AURELIA WEALTH</span></span>
      )}
    </span>
  );
}
