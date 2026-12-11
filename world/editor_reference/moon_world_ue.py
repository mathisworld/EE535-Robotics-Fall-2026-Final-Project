"""Run inside the live UE4 Blocks world; caller supplies request and output_file."""
import json
import traceback
import unreal as ue

def apply_world(request):
    world=ue.find_object(None,"/Game/FlyingCPP/Maps/FlyingExampleMap.FlyingExampleMap")
    result=[]
    for actor in ue.GameplayStatics.get_all_actors_of_class(world,ue.Actor):
        name=actor.get_name()
        if not any(k in (name+actor.get_class().get_name()).lower() for k in ("sky","light","postprocess","fog","atmosphere")):
            continue
        row={"actor":name,"class":actor.get_class().get_path_name(),"components":[]}
        result.append(row)
        for comp in actor.get_components_by_class(ue.ActorComponent):
            info={"name":comp.get_name(),"class":comp.get_class().get_name()}
            row["components"].append(info)
            change=request["mode"]!="inspect"
            night=request["mode"]=="moon"
            if change and isinstance(comp,ue.LightComponentBase):
                comp.set_mobility(ue.ComponentMobility.MOVABLE)
                if isinstance(comp,ue.SkyLightComponent):
                    comp.set_editor_property("source_type",ue.SkyLightSourceType.SLS_SPECIFIED_CUBEMAP if night else ue.SkyLightSourceType.SLS_CAPTURED_SCENE)
                    if night:
                        cube=ue.load_object(None,"/Engine/MapTemplates/Sky/DaylightAmbientCubemap.DaylightAmbientCubemap")
                        assert cube
                        comp.set_cubemap(cube)
                    comp.recapture_sky()
                    info["ambient_source"]=str(comp.get_editor_property("source_type"))
                    info["ambient_cube"]=str(comp.get_editor_property("cubemap"))
                level=request["directional"] if isinstance(comp,ue.DirectionalLightComponent) else request["ambient"]
                comp.set_intensity(level)
                comp.set_light_color(ue.LinearColor(*([.68,.79,1.,1.] if night else [1.,1.,1.,1.])))
            if change and isinstance(comp,(ue.ExponentialHeightFogComponent,ue.AtmosphericFogComponent)):
                comp.set_visibility(not night)
                info["visible"]=bool(comp.is_visible())
            if isinstance(comp,ue.LightComponentBase):
                info["intensity"]=comp.get_editor_property("intensity")
                info["color"]=str(comp.get_editor_property("light_color"))
            if isinstance(comp,ue.MeshComponent):
                info["materials"]=[m.get_path_name() if m else None for m in comp.get_materials()]
                if isinstance(comp,ue.StaticMeshComponent) and comp.static_mesh:
                    info["mesh"]=comp.static_mesh.get_path_name()
                for m in comp.get_materials():
                    if isinstance(m,ue.MaterialInstance):
                        if change and name=="SkyShereBlueprint":
                            for key,val in request["scalars"].items():
                                m.set_scalar_parameter_value(key,val)
                            for key,val in request["vectors"].items():
                                m.set_vector_parameter_value(key,ue.LinearColor(*val,1.))
                        info["parent"]=m.get_editor_property("parent").get_path_name()
                        for key in ("scalar_parameter_values","vector_parameter_values"):
                            info[key]=[str(p) for p in m.get_editor_property(key)]
            if isinstance(actor,ue.PostProcessVolume):
                st=actor.get_editor_property("settings")
                row["exposure"]={k: str(st.get_editor_property(k)) for k in ("auto_exposure_min_brightness","auto_exposure_max_brightness","auto_exposure_bias")}
    return result

try:
    result={"actors":apply_world(request)}
except Exception:
    result={"error":traceback.format_exc()}
with open(output_file,"w") as output:
    json.dump(result,output,indent=2)
