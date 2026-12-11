"""Adjust real SkyLight lower-hemisphere radiance; restore the original for reference views."""
import json,os,traceback
import unreal as ue
def configure_fill(level):
    w=ue.find_object(None,'/Game/FlyingCPP/Maps/FlyingExampleMap.FlyingExampleMap')
    sky=next(a for a in ue.GameplayStatics.get_all_actors_of_class(w,ue.SkyLight) if a.get_name()=='SkyLight_1')
    comp=sky.get_component_by_class(ue.SkyLightComponent)
    if not os.path.isfile(fill_baseline):
        c=comp.get_editor_property('lower_hemisphere_color')
        with open(fill_baseline,'w') as f: json.dump(dict(enabled=comp.get_editor_property('lower_hemisphere_is_black'),color=[c.r,c.g,c.b,c.a]),f)
    with open(fill_baseline) as f: original=json.load(f)
    tint=globals().get('fill_rgb',[.68,.79,1.])
    color=[level*k for k in tint]+[1.] if level else original['color']
    comp.set_editor_property('lower_hemisphere_is_black',True if level else original['enabled'])
    comp.set_lower_hemisphere_color(ue.LinearColor(*color))
    comp.recapture_sky()
    c=comp.get_editor_property('lower_hemisphere_color')
    return [{'actor':sky.get_name(),'lower_hemisphere_color':[c.r,c.g,c.b,c.a],'intensity':c.b if level else 0.}]
try: result={'sources':configure_fill(fill_level)}
except Exception: result={'error':traceback.format_exc()}
with open(fill_file,'w') as out: json.dump(result,out,indent=2)
