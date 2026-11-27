"""Operator-only L2 curriculum policy and data-checkpoint routing."""

def difficulty_for_rating(rating):
    if rating < 600:return None
    return min(5,1+(rating-600)//400)


def half_points(stats):
    if stats['games']!=40 or sum(stats[k] for k in ('wins','draws','losses'))!=40:
        raise ValueError('Curriculum requires one complete40-game L2 panel')
    return 2*stats['wins']+stats['draws']


def decisions(points):
    level=1;previous=None;rows=[]
    for point in sorted(points,key=lambda p:p['step']):
        step=point['step'];stats=point['levels'][0]['statistics'];score=half_points(stats)
        if point['levels'][0]['level']!=2:raise ValueError('Curriculum must use L2 results')
        promote=previous is not None and score-previous>=8 and level<5
        next_level=level+int(promote)
        rows.append({'step':step,'training_difficulty':None if step==0 else level,
            'half_points':score,'score':score/80,'previous_half_points':previous,
            'improvement_pp':None if previous is None else (score-previous)*100/80,
            'promote':promote,'next_difficulty':next_level,'statistics':stats,
            'model_path':point['model_path']})
        level=next_level;previous=score
    return rows


class RoutedLoader:
    """Restore native loader state in-band; retain RNG but reset cursor at a band change."""
    def __init__(self,loader,difficulty):
        self.loader,self.difficulty=loader,difficulty
        self.restoration=None
    def __len__(self):return len(self.loader)
    def __iter__(self):return iter(self.loader)
    def __next__(self):return next(self.loader)
    def __getattr__(self,name):return getattr(self.loader,name)
    def state_dict(self):
        return {'curriculum_version':1,'difficulty':self.difficulty,
                'sampler_rng':self.loader.sampler.generator.get_state(),'loader':self.loader.state_dict()}
    def load_state_dict(self,state):
        if state['difficulty']==self.difficulty:
            self.loader.load_state_dict(state['loader']);self.restoration='exact_loader_resume'
        else:
            self.loader.sampler.generator.set_state(state['sampler_rng'])
            self.restoration='band_change_rng_preserved_cursor_reset'
