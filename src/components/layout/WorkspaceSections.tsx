import { useEffect, useState, type ComponentType } from 'react';
import { motion } from 'motion/react';
import { Tabs, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { SPRING_TACTILE } from '@/lib/cn';

interface SectionLink { id: string; label: string }

/** A light, scroll-linked index. It never resets controls in the other sections. */
export function SectionIndex({ links }: {links: SectionLink[]}) {
  const [current, setCurrent] = useState(links[0].id);
  const ids = links.map(item => item.id).join('|');
  useEffect(() => {
    let pending = 0;
    const idsList = ids.split('|');
    const update = () => {
      pending = 0;
      let active = idsList[0];
      for (const id of idsList) {
        const target = document.getElementById(id);
        if (target && target.getBoundingClientRect().top <= 168) active = id;
      }
      setCurrent(active);
    };
    const scroll = () => { if (!pending) pending = requestAnimationFrame(update); };
    update();
    window.addEventListener('scroll', scroll, { passive: true });
    window.addEventListener('resize', scroll);
    return () => {
      cancelAnimationFrame(pending);
      window.removeEventListener('scroll', scroll);
      window.removeEventListener('resize', scroll);
    };
  }, [ids]);
  return (
    <nav aria-label="本页目录" className="section-index">
      {links.map(({id, label}) => (
        <button key={id} type="button" aria-current={current === id ? 'location' : undefined} onClick={() => {
          document.getElementById(id)?.scrollIntoView({
            block: 'start', behavior: matchMedia('(prefers-reduced-motion:reduce)').matches ? 'instant' : 'smooth',
          });
        }}>
          {label}
          {current === id && <motion.span layoutId={`index-${ids}`} transition={SPRING_TACTILE} />}
        </button>
      ))}
    </nav>
  );
}

type View<T extends string> = {id: T; labelCn: string; icon: ComponentType; subCn?: string};

export function ViewTabs<T extends string>({ value, items, onChange, label, panelId }: {
  value: T; items: readonly View<T>[]; onChange: (id: T) => void; label: string; panelId: string;
}) {
  return (
    <Tabs className="view-tabs" value={value} onValueChange={id => onChange(id as T)}>
      <TabsList variant="line" aria-label={label}>
        {items.map(({id, labelCn, icon:Icon, subCn}) => (
          <TabsTrigger key={id} value={id} title={subCn}
            id={`${panelId}-${id}`} aria-controls={value === id ? panelId : undefined}>
            <Icon />{labelCn}
          </TabsTrigger>
        ))}
      </TabsList>
    </Tabs>
  );
}
