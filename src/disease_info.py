"""Short descriptions and general management tips for each PlantVillage disease.

General guidance only, not agronomic advice; always confirm with a local agriculture expert.
"""

# keyed by the disease part of the folder name (after "___")
DISEASES = {
    "Apple_scab": (
        "Fungal disease (Venturia inaequalis): olive-green to dark velvety spots on leaves and fruit.",
        "Rake and destroy fallen leaves, prune for airflow, use resistant varieties, apply fungicide from bud break in wet weather."),
    "Black_rot": (
        "Fungal disease: brown leaf spots with purple margins, rotting fruit and cankers (apple) or shrivelled 'mummy' berries (grape).",
        "Remove mummified fruit and dead wood, prune for airflow, apply protective fungicide during the growing season."),
    "Cedar_apple_rust": (
        "Fungal disease that alternates between apple and juniper/cedar: bright orange-yellow leaf spots.",
        "Remove nearby juniper galls where possible, plant resistant varieties, apply fungicide in spring."),
    "Powdery_mildew": (
        "Fungal disease: white powdery growth on leaf surfaces, leaves may curl and yellow.",
        "Improve airflow and sunlight, avoid excess nitrogen, remove infected leaves, use sulphur or potassium bicarbonate sprays."),
    "Cercospora_leaf_spot Gray_leaf_spot": (
        "Fungal disease of maize: long rectangular grey-tan lesions between leaf veins.",
        "Rotate crops, till or remove crop residue, plant resistant hybrids, apply fungicide if severe before tasselling."),
    "Common_rust_": (
        "Fungal disease of maize: small reddish-brown powdery pustules on both leaf surfaces.",
        "Plant resistant hybrids; fungicide is rarely needed unless infection is early and heavy."),
    "Northern_Leaf_Blight": (
        "Fungal disease of maize: long cigar-shaped grey-green to tan lesions.",
        "Use resistant hybrids, rotate crops, manage residue, apply fungicide if lesions appear early."),
    "Esca_(Black_Measles)": (
        "Fungal trunk disease of grapevine: 'tiger-stripe' leaf discolouration and dark-spotted berries.",
        "No cure: prune in dry weather, protect pruning wounds, remove badly affected vines."),
    "Leaf_blight_(Isariopsis_Leaf_Spot)": (
        "Fungal disease of grapevine: irregular dark brown spots that can cause early leaf drop.",
        "Remove infected leaves, improve canopy airflow, apply protective fungicide."),
    "Haunglongbing_(Citrus_greening)": (
        "Bacterial disease spread by the Asian citrus psyllid: blotchy yellow mottling, lopsided bitter fruit. Incurable.",
        "Control psyllids, remove infected trees to protect others, use certified disease-free nursery plants."),
    "Bacterial_spot": (
        "Bacterial disease (Xanthomonas): small dark water-soaked spots on leaves and fruit, often with yellow halos.",
        "Use disease-free seed and transplants, avoid overhead watering, rotate crops, copper-based sprays help limit spread."),
    "Early_blight": (
        "Fungal disease (Alternaria): brown spots with concentric 'target' rings, starting on older lower leaves.",
        "Remove infected lower leaves, mulch, water at the base, rotate crops, apply fungicide such as chlorothalonil or mancozeb."),
    "Late_blight": (
        "Destructive water mould (Phytophthora infestans): large dark greasy lesions, white growth under leaves in humid weather.",
        "Act quickly: remove and destroy infected plants, avoid wet foliage, use resistant varieties and protective fungicide."),
    "Leaf_scorch": (
        "Fungal disease of strawberry: small purple spots that merge until the leaf looks scorched.",
        "Remove infected leaves, avoid overhead watering, renovate beds after harvest, plant resistant cultivars."),
    "Leaf_Mold": (
        "Fungal disease of tomato, common in greenhouses: yellow patches above, olive-green mould below.",
        "Lower humidity and improve ventilation, space plants, remove infected leaves, use resistant varieties."),
    "Septoria_leaf_spot": (
        "Fungal disease of tomato: many small circular spots with dark borders and grey centres.",
        "Remove infected lower leaves, mulch, avoid overhead watering, rotate crops, apply fungicide."),
    "Spider_mites Two-spotted_spider_mite": (
        "Pest damage: tiny mites cause yellow stippling and fine webbing, worst in hot dry weather.",
        "Spray leaves with water, use insecticidal soap or neem oil, encourage predatory mites, avoid broad-spectrum insecticides."),
    "Target_Spot": (
        "Fungal disease (Corynespora): brown lesions with light centres and concentric rings on leaves and fruit.",
        "Improve airflow, remove crop debris, avoid wet foliage, apply fungicide."),
    "Tomato_Yellow_Leaf_Curl_Virus": (
        "Viral disease spread by whiteflies: upward-curling, yellowing leaves and stunted plants.",
        "Control whiteflies (yellow sticky traps, insect netting), remove infected plants, use resistant varieties."),
    "Tomato_mosaic_virus": (
        "Viral disease: light/dark green mosaic pattern and distorted leaves; spreads by touch and tools.",
        "Remove infected plants, disinfect tools and wash hands, use resistant varieties and clean seed."),
}

HEALTHY = ("The leaf looks healthy.", "Keep up regular watering, balanced nutrition and routine checks for pests.")


def get_info(class_name):
    """Return Markdown text describing the predicted class."""
    disease = class_name.partition("___")[2]
    if disease == "healthy":
        about, tips = HEALTHY
    else:
        about, tips = DISEASES.get(disease, ("No description available for this class.", "Consult a local agriculture expert."))
    return f"**What it is:** {about}\n\n**What to do:** {tips}"
