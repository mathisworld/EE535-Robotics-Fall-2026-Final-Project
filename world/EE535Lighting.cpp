// Runtime command for the Blocks game module. All changes are made before image capture.
#include "Engine/World.h"
#include "EngineUtils.h"
#include "HAL/IConsoleManager.h"
#include "Components/DirectionalLightComponent.h"
#include "Components/SkyLightComponent.h"
#include "Components/MeshComponent.h"
#include "Components/ExponentialHeightFogComponent.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Engine/TextureCube.h"
#include "Misc/FileHelper.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"

static FLinearColor ReadColor(const TArray<TSharedPtr<FJsonValue>>& Values) {
    return FLinearColor(Values[0]->AsNumber(), Values[1]->AsNumber(), Values[2]->AsNumber(), 1);
}

static void ApplyPreset(const TArray<FString>& Args, UWorld* World) {
    if (!World || Args.Num()!=3) return;
    FString Text;
    TSharedPtr<FJsonObject> All;
    if (!FFileHelper::LoadFileToString(Text,*Args[0]) ||
        !FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),All) ||
        !All->HasTypedField<EJson::Object>(Args[1])) return;
    const auto Preset=All->GetObjectField(Args[1]);
    const bool Night=Args[1]==TEXT("deep_night");
    const auto Tint=Night ? FLinearColor(.68f,.79f,1.f) : FLinearColor::White;
    bool Sky=false,Sun=false,Material=false;
    float Directional=0.f,Ambient=0.f;
    for (TActorIterator<AActor> It(World); It; ++It) {
        AActor* Actor=*It;
        TInlineComponentArray<UActorComponent*> Parts;
        Actor->GetComponents(Parts);
        for (auto* Part:Parts) {
            if (auto* Light=Cast<UDirectionalLightComponent>(Part)) {
                Light->SetMobility(EComponentMobility::Movable);
                Light->SetIntensity(Preset->GetNumberField(TEXT("directional")));
                Light->SetLightColor(Tint);
                Directional=Light->Intensity;
                Sun=FMath::IsNearlyEqual(Directional,(float)Preset->GetNumberField(TEXT("directional")));
            }
            if (auto* Light=Cast<USkyLightComponent>(Part)) {
                Light->SetMobility(EComponentMobility::Movable);
                Light->SourceType=Night ? SLS_SpecifiedCubemap : SLS_CapturedScene;
                if (Night) {
                    auto* Cube=LoadObject<UTextureCube>(nullptr,TEXT("/Engine/MapTemplates/Sky/DaylightAmbientCubemap.DaylightAmbientCubemap"));
                    if (!Cube) continue;
                    Light->SetCubemap(Cube);
                }
                static TMap<TWeakObjectPtr<USkyLightComponent>,TPair<bool,FLinearColor>> Original;
                if (!Original.Contains(Light)) Original.Add(Light,TPair<bool,FLinearColor>(Light->bLowerHemisphereIsBlack,Light->LowerHemisphereColor));
                const auto& Saved=Original.FindChecked(Light);
                Light->bLowerHemisphereIsBlack=Night || Saved.Key;
                FLinearColor Fill=Night ? Tint*Preset->GetNumberField(TEXT("horizontal_fill")) : Saved.Value;
                Fill.A=1.f;
                Light->SetLowerHemisphereColor(Fill);
                Light->SetIntensity(Preset->GetNumberField(TEXT("ambient")));
                Light->SetLightColor(Tint);
                Light->MarkRenderStateDirty();
                Light->RecaptureSky();
                Ambient=Light->Intensity;
                Sky=FMath::IsNearlyEqual(Ambient,(float)Preset->GetNumberField(TEXT("ambient")));
            }
            if (Part->GetClass()->GetFName()==FName(TEXT("AtmosphericFogComponent")) || Part->IsA<UExponentialHeightFogComponent>())
                CastChecked<USceneComponent>(Part)->SetVisibility(!Night);
            if (auto* Mesh=Cast<UMeshComponent>(Part)) {
                if (!Actor->GetName().Contains(TEXT("SkyShereBlueprint"))) continue;
                for (int32 i=0;i<Mesh->GetNumMaterials();++i) {
                    auto* MI=Cast<UMaterialInstanceDynamic>(Mesh->GetMaterial(i));
                    if (!MI) MI=Mesh->CreateDynamicMaterialInstance(i);
                    if (!MI) continue;
                    for (const auto& P:Preset->GetObjectField(TEXT("scalars"))->Values)
                        MI->SetScalarParameterValue(FName(*P.Key),P.Value->AsNumber());
                    for (const auto& P:Preset->GetObjectField(TEXT("vectors"))->Values)
                        MI->SetVectorParameterValue(FName(*P.Key),ReadColor(P.Value->AsArray()));
                    Material=true;
                    for (const auto& P:Preset->GetObjectField(TEXT("scalars"))->Values)
                        Material &= FMath::IsNearlyEqual(MI->K2_GetScalarParameterValue(FName(*P.Key)),(float)P.Value->AsNumber(),1.e-4f);
                    for (const auto& P:Preset->GetObjectField(TEXT("vectors"))->Values)
                        Material &= MI->K2_GetVectorParameterValue(FName(*P.Key)).Equals(ReadColor(P.Value->AsArray()),1.e-4f);
                }
            }
        }
    }
    if (Sky && Sun && Material)
        FFileHelper::SaveStringToFile(FString::Printf(TEXT("{\"preset\":\"%s\",\"map\":\"%s\",\"directional\":%.8f,\"ambient\":%.8f,\"sky\":true,\"sun\":true,\"material\":true}"),*Args[1],*World->GetMapName(),Directional,Ambient),*Args[2],FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM);
}
static FAutoConsoleCommandWithWorldAndArgs LightingCommand(TEXT("ee535.Light"),TEXT("config preset receipt"),FConsoleCommandWithWorldAndArgsDelegate::CreateStatic(&ApplyPreset));
