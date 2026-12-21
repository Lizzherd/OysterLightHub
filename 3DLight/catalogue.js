// Interoperability data • TT AI 2.6.6 • public control values only.
// Source IDs are stable across Chinese and English user interfaces.
(function (root) {
  "use strict";
  const catalogue = {
    types: {
      "daylight": {"name":"Daylight","group":"自然光","label":"☀️ 日光 (Daylight)","color":"#FFF9EF","intensity":100,"penumbra":0.35},
      "soft_daylight": {"name":"Soft Daylight","group":"自然光","label":"🌤️ 柔日光 (Soft Daylight)","color":"#F4F7FF","intensity":86,"penumbra":0.78},
      "moonlight": {"name":"Moonlight","group":"自然光","label":"🌙 月光 (Moonlight)","color":"#B9C6E3","intensity":32,"penumbra":0.6},
      "studio_key": {"name":"Standard Reflector","group":"专业设备","label":"◎ 标准罩 (Standard Reflector)","color":"#FFFDF9","intensity":110,"penumbra":0.35},
      "studio_fill": {"name":"Deep Parabolic","group":"专业设备","label":"◔ 深抛 (Deep Parabolic)","color":"#F3F7FF","intensity":55,"penumbra":0.8},
      "rim_light": {"name":"Snoot","group":"专业设备","label":"▷ 束光筒 (Snoot)","color":"#FFF2D6","intensity":75,"penumbra":0.3},
      "softbox": {"name":"Softbox","group":"专业设备","label":"▣ 柔光箱 / 伞 / 屏 (Softbox)","color":"#FFF9F0","intensity":90,"penumbra":0.75},
      "spot_light": {"name":"Fresnel Spot","group":"专业设备","label":"✦ 菲涅尔聚光灯 (Fresnel Spot)","color":"#FFFFFF","intensity":120,"penumbra":0.2},
      "ring_light": {"name":"Beauty Dish","group":"专业设备","label":"◌ 雷达罩 (Beauty Dish)","color":"#FFFBF8","intensity":92,"penumbra":0.85},
      "tungsten": {"name":"Tungsten","group":"室内灯","label":"💡 暖白钨丝灯 (Tungsten)","color":"#FFD9A6","intensity":68,"penumbra":0.55},
      "fluorescent": {"name":"Fluorescent","group":"室内灯","label":"💡 冷白荧光灯 (Fluorescent)","color":"#EAFBFF","intensity":72,"penumbra":0.6},
      "candlelight": {"name":"Candlelight","group":"氛围灯","label":"🕯️ 烛光 (Candlelight)","color":"#FF9A3D","intensity":28,"penumbra":0.9},
      "firelight": {"name":"Firelight","group":"氛围灯","label":"🔥 火光 (Firelight)","color":"#FF7A1A","intensity":52,"penumbra":0.82},
      "godray": {"name":"Godray","group":"氛围灯","label":"🌫️ 丁达尔光 (Godray)","color":"#FBE8B8","intensity":64,"penumbra":0.88},
      "neon": {"name":"Neon","group":"氛围灯","label":"🌈 霓虹灯 (Neon)","color":"#FF2DB7","intensity":80,"penumbra":0.35}
    },
    textures: {"none":"无","leaves":"树叶","water":"海底水波","window1":"百叶窗","window2":"格栅窗","church":"教堂窗户"},
    quick: {
      "left": {"horizontalAngle":270,"verticalAngle":90},
      "top": {"horizontalAngle":0,"verticalAngle":0},
      "right": {"horizontalAngle":90,"verticalAngle":90},
      "front": {"horizontalAngle":0,"verticalAngle":90},
      "bottom": {"horizontalAngle":0,"verticalAngle":180},
      "back": {"horizontalAngle":180,"verticalAngle":90}
    },
    modes: [
      "无",
      "Unreal Engine 5",
      "Blender Cycles",
      "Blender Eevee",
      "Cinema 4D Redshift",
      "Cinema 4D Physical Renderer",
      "Octane Render",
      "V-Ray",
      "Arnold",
      "Unity HDRP",
      "Marmoset Toolbag",
      "KeyShot"
    ],
    directions: {
      "top-down-front": "俯射-前方",
      "top-down-right": "俯射-右侧",
      "top-down-back": "俯射-后方",
      "top-down-left": "俯射-左侧",
      "bottom-up-front": "仰射-前方",
      "bottom-up-right": "仰射-右侧",
      "bottom-up-back": "仰射-后方",
      "bottom-up-left": "仰射-左侧",
      "front-upper": "前上方",
      "front-right-upper": "前右上",
      "right-upper": "右上方",
      "back-right-upper": "后右上",
      "back-upper": "后上方",
      "back-left-upper": "后左上",
      "left-upper": "左上方",
      "front-left-upper": "前左上",
      "front-lower": "前下方",
      "front-right-lower": "前右下",
      "right-lower": "右下方",
      "back-right-lower": "后右下",
      "back-lower": "后下方",
      "back-left-lower": "后左下",
      "left-lower": "左下方",
      "front-left-lower": "前左下",
      "front": "前方",
      "front-right": "前右",
      "right": "右侧",
      "back-right": "后右",
      "back": "后方",
      "back-left": "后左",
      "left": "左侧",
      "front-left": "前左"
    },
    effects: {
      skylight: {
        "dawn_6": {"label":"清晨 6:00","skyColor":"#D7E0F0","groundColor":"#2D3340","fillColor":"#F2CFB4","hemiIntensity":0.3,"fillIntensity":0.12},
        "morning_8": {"label":"早上 8:00","skyColor":"#DFE9F8","groundColor":"#2A3342","fillColor":"#F6DABD","hemiIntensity":0.34,"fillIntensity":0.13},
        "morning_10": {"label":"上午 10:00","skyColor":"#D9E7FA","groundColor":"#273344","fillColor":"#C9DCF8","hemiIntensity":0.38,"fillIntensity":0.15},
        "noon_12": {"label":"正午 12:00","skyColor":"#D2E3FB","groundColor":"#233245","fillColor":"#B9D4FB","hemiIntensity":0.42,"fillIntensity":0.17},
        "afternoon_15": {"label":"下午 3:00","skyColor":"#D9E1F1","groundColor":"#28303D","fillColor":"#E6D2B8","hemiIntensity":0.36,"fillIntensity":0.14},
        "golden_hour": {"label":"黄金时刻","skyColor":"#E9BE8C","groundColor":"#372A22","fillColor":"#F2D3A6","hemiIntensity":0.34,"fillIntensity":0.14},
        "blue_hour": {"label":"蓝调时刻","skyColor":"#90A0CA","groundColor":"#1F2736","fillColor":"#ADC0EA","hemiIntensity":0.28,"fillIntensity":0.11},
        "night_21": {"label":"夜晚 21:00","skyColor":"#67789E","groundColor":"#151A25","fillColor":"#91A4CF","hemiIntensity":0.18,"fillIntensity":0.07}
      },
      fog: {
        "mist": {"label":"薄雾","color":"#DCE8FF","density":24,"range":72,"height":30},
        "volumetric": {"label":"体积雾","color":"#E5D7B8","density":44,"range":54,"height":58},
        "ground": {"label":"贴地雾","color":"#E7EEF8","density":36,"range":63,"height":18},
        "stage": {"label":"舞台烟","color":"#CAD9FF","density":48,"range":46,"height":34}
      },
      cloud: {
        "soft": {"label":"柔云","color":"#E8EEF8","amount":32,"range":68,"height":76},
        "layered": {"label":"层云","color":"#D8E2F2","amount":56,"range":82,"height":72},
        "sunset": {"label":"霞云","color":"#FFD8B6","amount":44,"range":64,"height":70},
        "storm": {"label":"风暴云","color":"#AEBFD8","amount":74,"range":88,"height":64}
      },
      weather: {
        "drizzle": {"kind":"rain","label":"小雨","color":"#DDE7F5","amount":32,"wind":22,"depth":48},
        "rain": {"kind":"rain","label":"中雨","color":"#D3E0F2","amount":50,"wind":28,"depth":54},
        "heavy_rain": {"kind":"rain","label":"大雨","color":"#CDDDF1","amount":64,"wind":34,"depth":57},
        "downpour": {"kind":"rain","label":"暴雨","color":"#C4D4ED","amount":78,"wind":46,"depth":62},
        "thunderstorm": {"kind":"rain","label":"雷阵雨","color":"#BECFE8","amount":72,"wind":52,"depth":60},
        "snow": {"kind":"snow","label":"小雪","color":"#F3F7FF","amount":30,"wind":18,"depth":52},
        "mid_snow": {"kind":"snow","label":"中雪","color":"#EEF5FF","amount":52,"wind":26,"depth":58},
        "heavy_snow": {"kind":"snow","label":"大雪","color":"#ECF4FF","amount":66,"wind":36,"depth":62},
        "blizzard": {"kind":"snow","label":"暴雪","color":"#EAF2FF","amount":78,"wind":54,"depth":66},
        "dust": {"kind":"sand","label":"浮尘","color":"#D8C29A","amount":26,"wind":14,"depth":44},
        "blowing_sand": {"kind":"sand","label":"扬沙","color":"#CFB488","amount":44,"wind":28,"depth":50},
        "sandstorm": {"kind":"sand","label":"沙尘暴","color":"#C6A776","amount":62,"wind":46,"depth":58},
        "severe_sandstorm": {"kind":"sand","label":"强沙尘暴","color":"#BB9A67","amount":76,"wind":60,"depth":64},
        "extreme_sandstorm": {"kind":"sand","label":"特强沙尘暴","color":"#B08C58","amount":88,"wind":74,"depth":70}
      },
      dispersion: {
        "prism": {"label":"棱镜","amount":36,"spread":42,"angle":24},
        "halo": {"label":"炫光","amount":48,"spread":58,"angle":0},
        "crystal": {"label":"晶体","amount":54,"spread":36,"angle":62},
        "neon": {"label":"霓虹","amount":66,"spread":52,"angle":320}
      }
    },
    presets: [
      {
        id: "preset_studio_key_portrait", name: "标准罩人像主光（45°）",
        skylight: {"enabled":false,"preset":"noon_12"},
        lights: [
          {"lightType":"studio_key","lightColor":"#FFF7ED","horizontalAngle":35,"verticalAngle":55,"distance":6.5,"intensity":110,"colorTemperature":6000}
        ]
      },
      {
        id: "preset_studio_fill_soft", name: "深抛补光（侧前）",
        skylight: {"enabled":false,"preset":"noon_12"},
        lights: [
          {"lightType":"studio_fill","lightColor":"#F3F7FF","horizontalAngle":325,"verticalAngle":70,"distance":8.5,"intensity":60,"colorTemperature":6900}
        ]
      },
      {
        id: "preset_rim_backlight", name: "束光筒轮廓光（背侧）",
        skylight: {"enabled":false,"preset":"noon_12"},
        lights: [
          {"lightType":"rim_light","lightColor":"#FFE8C9","horizontalAngle":160,"verticalAngle":65,"distance":7.8,"intensity":85,"colorTemperature":4900}
        ]
      },
      {
        id: "preset_spot_top_hard", name: "菲涅尔聚光（顶部）",
        skylight: {"enabled":false,"preset":"noon_12"},
        lights: [
          {"lightType":"spot_light","lightColor":"#FFFFFF","horizontalAngle":0,"verticalAngle":20,"distance":6,"intensity":125,"colorTemperature":6600}
        ]
      },
      {
        id: "preset_ring_front_beauty", name: "雷达罩美颜光（正面）",
        skylight: {"enabled":false,"preset":"noon_12"},
        lights: [
          {"lightType":"ring_light","lightColor":"#FFFBF8","horizontalAngle":0,"verticalAngle":85,"distance":5,"intensity":90,"colorTemperature":6400}
        ]
      },
      {
        id: "preset_golden_hour_warm", name: "日落暖光（侧前）",
        skylight: {"enabled":false,"preset":"golden_hour"},
        lights: [
          {"lightType":"daylight","lightColor":"#FFCC88","horizontalAngle":300,"verticalAngle":72,"distance":9,"intensity":95,"colorTemperature":3500}
        ]
      },
      {
        id: "preset_overcast_soft", name: "阴天漫射（均匀）",
        skylight: {"enabled":false,"preset":"morning_10"},
        lights: [
          {"lightType":"soft_daylight","lightColor":"#EAF2FF","horizontalAngle":40,"verticalAngle":75,"distance":10.5,"intensity":68,"colorTemperature":7200}
        ]
      },
      {
        id: "preset_moonlight_side_back", name: "月光侧逆（冷调）",
        skylight: {"enabled":false,"preset":"night_21"},
        lights: [
          {"lightType":"moonlight","lightColor":"#B8C9EE","horizontalAngle":220,"verticalAngle":62,"distance":10,"intensity":42,"colorTemperature":11000}
        ]
      },
      {
        id: "preset_window_portrait", name: "窗边人像（柔和侧光）",
        skylight: {"enabled":false,"preset":"morning_8"},
        lights: [
          {"lightType":"soft_daylight","lightColor":"#F6F0E2","horizontalAngle":302,"verticalAngle":68,"distance":8.2,"intensity":84,"colorTemperature":5600}
        ]
      },
      {
        id: "preset_godray_atmosphere", name: "丁达尔氛围（斜向穿透）",
        skylight: {"enabled":false,"preset":"noon_12"},
        lights: [
          {"lightType":"godray","lightColor":"#F8E4B5","horizontalAngle":36,"verticalAngle":46,"distance":9.4,"intensity":66,"colorTemperature":4500}
        ]
      },
      {
        id: "preset_multi_classic_three_point", name: "多灯｜经典三点布光",
        skylight: {"enabled":false,"preset":"noon_12"},
        lights: [
          {"lightType":"studio_key","lightColor":"#FFF7ED","horizontalAngle":32,"verticalAngle":58,"distance":6.4,"intensity":112,"colorTemperature":6000},
          {"lightType":"studio_fill","lightColor":"#EEF5FF","horizontalAngle":328,"verticalAngle":72,"distance":8.8,"intensity":58,"colorTemperature":7100},
          {"lightType":"rim_light","lightColor":"#FFECD4","horizontalAngle":165,"verticalAngle":64,"distance":7.6,"intensity":82,"colorTemperature":5200}
        ]
      },
      {
        id: "preset_multi_product_soft_quad", name: "多灯｜产品柔光四灯",
        skylight: {"enabled":true,"preset":"morning_10"},
        lights: [
          {"lightType":"softbox","lightColor":"#FFF9F0","horizontalAngle":28,"verticalAngle":66,"distance":7.2,"intensity":92,"colorTemperature":6100},
          {"lightType":"softbox","lightColor":"#FFF9F0","horizontalAngle":332,"verticalAngle":66,"distance":7.2,"intensity":92,"colorTemperature":6100},
          {"lightType":"soft_daylight","lightColor":"#EAF2FF","horizontalAngle":140,"verticalAngle":80,"distance":9.8,"intensity":46,"colorTemperature":7200},
          {"lightType":"soft_daylight","lightColor":"#EAF2FF","horizontalAngle":220,"verticalAngle":80,"distance":9.8,"intensity":46,"colorTemperature":7200}
        ]
      },
      {
        id: "preset_multi_cinematic_teal_orange", name: "多灯｜电影感冷暖对打",
        skylight: {"enabled":false,"preset":"noon_12"},
        lights: [
          {"lightType":"tungsten","lightColor":"#FFD49B","horizontalAngle":30,"verticalAngle":60,"distance":6.8,"intensity":102,"colorTemperature":3900},
          {"lightType":"fluorescent","lightColor":"#7EC6FF","horizontalAngle":210,"verticalAngle":68,"distance":7.8,"intensity":76,"colorTemperature":11000},
          {"lightType":"rim_light","lightColor":"#FFD89E","horizontalAngle":160,"verticalAngle":56,"distance":8.4,"intensity":62,"colorTemperature":4000}
        ]
      },
      {
        id: "preset_multi_night_street", name: "多灯｜夜景街拍氛围",
        skylight: {"enabled":true,"preset":"night_21"},
        lights: [
          {"lightType":"moonlight","lightColor":"#BDD1F2","horizontalAngle":318,"verticalAngle":70,"distance":7.6,"intensity":52,"colorTemperature":11000},
          {"lightType":"neon","lightColor":"#FF4FC8","horizontalAngle":52,"verticalAngle":86,"distance":8.7,"intensity":74,"colorTemperature":3600},
          {"lightType":"tungsten","lightColor":"#FFB26B","horizontalAngle":178,"verticalAngle":76,"distance":9.2,"intensity":40,"colorTemperature":3000}
        ]
      },
      {
        id: "preset_multi_portrait_studio", name: "多灯｜人像棚拍",
        skylight: {"enabled":false,"preset":"noon_12"},
        lights: [
          {"lightType":"studio_key","lightColor":"#FFECC9","horizontalAngle":24,"verticalAngle":58,"distance":6.6,"intensity":112,"colorTemperature":5000},
          {"lightType":"studio_fill","lightColor":"#EAF3FF","horizontalAngle":338,"verticalAngle":74,"distance":8.2,"intensity":52,"colorTemperature":7200},
          {"lightType":"rim_light","lightColor":"#BFD8FF","horizontalAngle":152,"verticalAngle":60,"distance":8.8,"intensity":68,"colorTemperature":10900},
          {"lightType":"neon","lightColor":"#FF5ED0","horizontalAngle":210,"verticalAngle":82,"distance":9.6,"intensity":44,"colorTemperature":3600}
        ]
      },
      {
        id: "preset_multi_studio_kicker", name: "多灯｜棚拍高反差",
        skylight: {"enabled":false,"preset":"noon_12"},
        lights: [
          {"lightType":"spot_light","lightColor":"#FFF0D8","horizontalAngle":18,"verticalAngle":54,"distance":6.2,"intensity":120,"colorTemperature":5400},
          {"lightType":"studio_fill","lightColor":"#E7F1FF","horizontalAngle":332,"verticalAngle":72,"distance":8.6,"intensity":46,"colorTemperature":7300},
          {"lightType":"rim_light","lightColor":"#AFCBFF","horizontalAngle":142,"verticalAngle":58,"distance":8.4,"intensity":76,"colorTemperature":11000},
          {"lightType":"neon","lightColor":"#FF66D8","horizontalAngle":246,"verticalAngle":80,"distance":10,"intensity":38,"colorTemperature":3900}
        ]
      },
      {
        id: "preset_multi_soft_beauty", name: "多灯｜柔光棚拍",
        skylight: {"enabled":true,"preset":"golden_hour"},
        lights: [
          {"lightType":"softbox","lightColor":"#FFF7EE","horizontalAngle":26,"verticalAngle":62,"distance":7,"intensity":98,"colorTemperature":6000},
          {"lightType":"studio_fill","lightColor":"#F1F7FF","horizontalAngle":334,"verticalAngle":68,"distance":7.4,"intensity":66,"colorTemperature":7000},
          {"lightType":"rim_light","lightColor":"#D6E6FF","horizontalAngle":168,"verticalAngle":64,"distance":8.6,"intensity":58,"colorTemperature":8400},
          {"lightType":"daylight","lightColor":"#FFD59B","horizontalAngle":292,"verticalAngle":86,"distance":9.4,"intensity":34,"colorTemperature":3900}
        ]
      }
    ]
  };
  function freeze(value) {
    if (value && typeof value === "object") {
      Object.values(value).forEach(freeze);
      Object.freeze(value);
    }
    return value;
  }
  if (typeof module === "object") module.exports = freeze(catalogue);
  else root.OysterCatalogue = freeze(catalogue);
})(globalThis);
