"""Stable names for the fixed model versions in models.json.

The order of the scene, body and material tables is significant. The
material order follows the 46-label subset of Apple's DMS taxonomy.
"""
SCENE = """墙面 建筑 天空 地面 树木 天花板 道路 床 窗户 草地 柜子 人行道 人物 泥地 门 桌面 山体 植物 窗帘 椅子 汽车 水面 装饰画 沙发 置物架 房屋 海面 镜子 地毯 田野 扶手椅 座位 围栏 书桌 岩石 衣柜 灯具 浴缸 栏杆 靠垫 基座 盒子 柱子 招牌 抽屉柜 柜台 沙地 水槽 高楼 壁炉 冰箱 看台 小路 台阶 跑道 箱子 台球桌 枕头 纱门 楼梯 河流 桥梁 书架 百叶窗 茶几 马桶 花卉 书本 山丘 长椅 台面 炉灶 棕榈树 岛台 电脑 转椅 船 吧台 游戏机 简屋 公交车 毛巾 光源 货车 塔 吊灯 雨棚 路灯 亭子 电视机 飞机 土路 衣物 杆子 陆地 扶手 自动扶梯 脚凳 瓶子 餐边柜 海报 舞台 厢型车 舰船 喷泉 传送带 顶篷 洗衣机 玩具 泳池 凳子 桶 篮子 瀑布 帐篷 包袋 摩托车 摇篮 烤箱 球 食物 梯级 储罐 商标 微波炉 花盆 动物 自行车 湖面 洗碗机 屏幕 毯子 雕塑 抽油烟机 壁灯 花瓶 信号灯 托盘 垃圾桶 风扇 码头 显示屏 盘子 显示器 公告栏 淋浴器 暖气片 玻璃杯 钟表 旗帜""".split()
COCO = dict(zip(
    [1,2,3,4,5,6,7,8,9,10,11,13,14,15,16,17,18,19,20,21,22,23,24,25,27,28,31,32,33,
     34,35,36,37,38,39,40,41,42,43,44,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,
     61,62,63,64,65,67,70,72,73,74,75,76,77,78,79,80,81,82,84,85,86,87,88,89,90],
    """人物 自行车 汽车 摩托车 飞机 公交车 火车 货车 船 信号灯 消火栓 停车标志 停车计时器 长椅 鸟 猫 狗 马 羊 牛 象 熊 斑马 长颈鹿 背包 伞 手提包 领带 行李箱 飞盘 滑雪板 单板 球 风筝 球棒 手套 滑板 冲浪板 球拍 瓶子 酒杯 杯子 叉子 刀 勺子 碗 香蕉 苹果 三明治 橙子 西兰花 胡萝卜 热狗 披萨 甜甜圈 蛋糕 椅子 沙发 盆栽 床 餐桌 马桶 电视机 笔记本电脑 鼠标 遥控器 键盘 手机 微波炉 烤箱 面包机 水槽 冰箱 书本 钟表 花瓶 剪刀 毛绒玩具 吹风机 牙刷""".split(),strict=True))
BODY = '背景 面部 头发 上衣 连衣裙 半身裙 裤子 腰带 包袋 帽子 围巾 眼镜 手臂 手 腿 足部 躯干 首饰'.split()
FACE = '背景 面部 眉毛 眉毛 眼睛 眼睛 眼镜 耳朵 耳朵 耳饰 鼻子 口腔 上唇 下唇 颈部 项链 衣领 头发 帽子'.split()
# Keys double as lookup keys for Yggdrasil's material guidance. Reserve zero for uncertainty.
MATERIAL_KEYS = """unknown hide bone brick cardboard carpet ceilingTile ceramic blackboard clutter concrete cork engineeredStone fabric fire foliage food fur gem glass hair ice leather metal mirror painted paper artwork clearPlastic plastic rubber sand skin sky snow soil stone marble tile wallpaper water wax whiteboard wicker wood bark asphalt""".split()
MATERIAL = """待确认 动物表皮 骨质 砖石 纸板 地毯 天花板材 陶瓷 黑板 混杂材质 混凝土 软木 人造石 布料 火焰 绿植 食物 绒毛 宝石 玻璃 发丝 冰 皮革 金属 镜面 漆面或灰泥 纸张 印刷品 透明塑料 塑料 橡胶 沙砾 皮肤 天空 雪 泥土 天然石材 抛光石材 瓷砖 壁纸 水面 蜡 白板 编织物 木材 树皮 沥青""".split()
assert len(SCENE)==150 and len(MATERIAL)==len(MATERIAL_KEYS)==47
