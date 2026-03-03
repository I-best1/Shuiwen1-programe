import pandas as pd
import numpy as np
import networkx as nx
from pyvis.network import Network
import json
import os
from datetime import datetime
import warnings
import time
import queue
import threading
import smtplib
from email.mime.text import MIMEText
import logging

warnings.filterwarnings('ignore')

# -------------------------- 1. 配置参数 --------------------------
CONFIG = {
    "data_path": "DATA",
    "graph_html": "yangshuo_3d_hydrology_graph.html",
    "monitor_data_path": "DATA/hydrology_monitor_data.csv",
    "relation_data_path": "DATA/yangshuo_water_kg.csv",
    "core_node": "漓江",
    "sphere_radius": 600,
    "layer_distance": 120,
    "extended_color_map": {
        "流域": "#06d6a0", "县域": "#ffd166", "干流": "#0096c7", "河流": "#48cae4",
        "溪流": "#90e0ef", "山冲": "#c8b6ff", "水利工程": "#ff7aa2", "监测点": "#ef4444",
        "指标": "#fb8500", "时间规则": "#9ef01a", "水文要素": "#7c3aed", "水文特征": "#f472b6",
        "水质等级": "#0ea5e9", "防洪标准": "#f97316", "功能类型": "#10b981", "降雨数据": "#3b82f6",
        "水位标准": "#ec4899", "水位状态": "#8b5cf6", "景区": "#f59e0b", "景点": "#64748b",
        "乡镇": "#22c55e", "农田": "#a3e635", "用地类型": "#65a30d", "默认": "#999999"
    }
}

# 全局定义属性类实体类型
attribute_entity_types = ["指标", "时间规则", "水文要素", "水文特征", "水质等级",
                          "防洪标准", "功能类型", "降雨数据", "水位标准", "水位状态"]

# -------------------------- 新增：基础配置补全（避免未定义报错） --------------------------
HARDWARE_CONFIG = {
    "data_source": "file",
    "serial_port": "COM3",
    "baud_rate": 9600,
    "tcp_host": "127.0.0.1",
    "tcp_port": 8080
}
DATA_QUEUE = queue.Queue()

# -------------------------- 新增：水文规则配置（核心修改，适配LSTM对接） --------------------------
logging.basicConfig(
    filename="hydrology_warning.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    encoding="utf-8"
)

WARNING_CONFIG = {
    "enable_email": False,
    "smtp_server": "smtp.qq.com",
    "smtp_port": 465,
    "sender_email": "your_email@qq.com",
    "sender_pwd": "your_email_auth_code",
    "receiver_emails": ["teacher@xxx.com", "yourself@xxx.com"],
    "warning_levels": {
        "mild": "⚠️  轻微异常",
        "warning": "🚨  预警级别",
        "danger": "🔥  危险级别"
    }
}

HYDROLOGY_RULES = {
    "section_rules": {
        "漓江": {
            "normal_water_level": (0.5, 3.0),
            "warning_water_level": 3.5,
            "danger_water_level": 4.5,
            "normal_velocity": (0.1, 1.5),
            "flood_season": (5, 9),
            "rainfall_threshold": 50
        },
        "遇龙河": {
            "normal_water_level": (0.3, 2.0),
            "warning_water_level": 2.5,
            "danger_water_level": 3.5,
            "normal_velocity": (0.05, 1.0),
            "flood_season": (5, 9),
            "rainfall_threshold": 40
        }
    },
    "judge_functions": {
        "is_noise": lambda data, rules: (
            data["water_level"] <= 0 or data["water_level"] > 10 or
            data["velocity"] < 0 or data["velocity"] > 5 or
            abs(data.get("water_level_change", 0)) > 0.5 or
            abs(data.get("velocity_change", 0)) > 0.5
        ),
        "is_real_extreme": lambda data, rules: (
            data["water_level"] >= rules["warning_water_level"] and
            (data["month"] in rules["flood_season"] or data.get("rainfall", 0) >= rules["rainfall_threshold"])
        ),
        "is_mild_abnormal": lambda data, rules: (
            (data["water_level"] < rules["normal_water_level"][0] or data["water_level"] > rules["normal_water_level"][1]) or
            (data["velocity"] < rules["normal_velocity"][0] or data["velocity"] > rules["normal_velocity"][1])
        )
    }
}

# -------------------------- 新增：核心工具函数（标准化，适配LSTM） --------------------------
def get_section_rules(section_name="漓江"):
    return HYDROLOGY_RULES["section_rules"].get(section_name, HYDROLOGY_RULES["section_rules"]["漓江"])

def is_flood_season(dt):
    month = dt.month
    section_rules = get_section_rules()
    return month in section_rules["flood_season"]

def calculate_data_change(df, col):
    df = df.copy()
    df[f"{col}_change"] = df[col].pct_change()
    df[f"{col}_diff"] = df[col].diff()
    df = df.fillna(0)
    return df

def judge_data_abnormal(data_row, section_name="漓江"):
    section_rules = get_section_rules(section_name)
    try:
        water_level = float(data_row["water_level"])
        velocity = float(data_row["velocity"])
        dt = pd.to_datetime(data_row["datetime"])
        rainfall = float(data_row.get("rainfall", 0))
    except (ValueError, KeyError):
        return "noise", True, "none", 1

    data = {
        "datetime": dt,
        "month": dt.month,
        "water_level": water_level,
        "velocity": velocity,
        "rainfall": rainfall,
        "water_level_change": data_row.get("water_level_change", 0),
        "velocity_change": data_row.get("velocity_change", 0),
        "is_flood_season": is_flood_season(dt)
    }

    if HYDROLOGY_RULES["judge_functions"]["is_noise"](data, section_rules):
        return "noise", True, "none", 1

    if HYDROLOGY_RULES["judge_functions"]["is_real_extreme"](data, section_rules):
        if water_level >= section_rules["danger_water_level"]:
            return "extreme", False, "danger", 4
        elif water_level >= section_rules["warning_water_level"]:
            return "extreme", False, "warning", 3

    if HYDROLOGY_RULES["judge_functions"]["is_mild_abnormal"](data, section_rules):
        return "mild", False, "mild", 2

    return "normal", False, "none", 0

def send_warning_email(warning_level, data_row, section_name):
    if not WARNING_CONFIG["enable_email"] or warning_level not in ["warning", "danger"]:
        return
    try:
        section_rules = get_section_rules(section_name)
        subject = f"{WARNING_CONFIG['warning_levels'][warning_level]} - {section_name}水文异常"
        content = f"""
        <h3>{WARNING_CONFIG['warning_levels'][warning_level]}</h3>
        <p>监测断面：{section_name}</p>
        <p>监测时间：{data_row['datetime']}</p>
        <p>当前水位：{data_row['water_level']}m（预警：{section_rules['warning_water_level']}m，危险：{section_rules['danger_water_level']}m）</p>
        <p>当前流速：{data_row['velocity']}m/s（正常范围：{section_rules['normal_velocity']}m/s）</p>
        <p>是否汛期：{is_flood_season(pd.to_datetime(data_row['datetime']))}</p>
        """
        msg = MIMEText(content, "html", "utf-8")
        msg["From"] = WARNING_CONFIG["sender_email"]
        msg["To"] = ",".join(WARNING_CONFIG["receiver_emails"])
        msg["Subject"] = subject
        server = smtplib.SMTP_SSL(WARNING_CONFIG["smtp_server"], WARNING_CONFIG["smtp_port"])
        server.login(WARNING_CONFIG["sender_email"], WARNING_CONFIG["sender_pwd"])
        server.sendmail(WARNING_CONFIG["sender_email"], WARNING_CONFIG["receiver_emails"], msg.as_string())
        server.quit()
        logging.info(f"✅ 预警邮件发送成功：{warning_level} - {section_name} - {data_row['datetime']}")
    except Exception as e:
        logging.error(f"❌ 预警邮件发送失败：{e}")

def process_abnormal_data(df_monitor, section_name="漓江"):
    if df_monitor is None or df_monitor.empty:
        return None, None

    df_clean = df_monitor.copy()
    df_clean = calculate_data_change(df_clean, "water_level")
    df_clean = calculate_data_change(df_clean, "velocity")
    df_clean["month"] = df_clean["datetime"].dt.month
    df_clean["is_flood_season"] = df_clean["datetime"].apply(is_flood_season)

    df_clean["abnormal_type"] = "normal"
    df_clean["is_noise"] = False
    df_clean["warning_level"] = "none"
    df_clean["label"] = 0

    warning_records = []
    for idx, row in df_clean.iterrows():
        abnormal_type, is_noise, warning_level, label = judge_data_abnormal(row.to_dict(), section_name)
        df_clean.loc[idx, "abnormal_type"] = abnormal_type
        df_clean.loc[idx, "is_noise"] = is_noise
        df_clean.loc[idx, "warning_level"] = warning_level
        df_clean.loc[idx, "label"] = label
        if warning_level != "none":
            warning_records.append(row.to_dict())
            logging.info(
                f"{WARNING_CONFIG['warning_levels'].get(warning_level, '⚠️  异常')} - {section_name} - {row['datetime']} - 水位：{row['water_level']}m - 标签：{label}"
            )
            send_warning_email(warning_level, row.to_dict(), section_name)

    df_warning = pd.DataFrame(warning_records) if warning_records else None

    logging.info(f"""
    ✅ 异常数据处理完成：
    - 总数据条数：{len(df_clean)}
    - 噪声数据条数：{df_clean['is_noise'].sum()}
    - 正常数据条数：{len(df_clean[df_clean['label'] == 0])}
    - 轻微异常条数：{len(df_clean[df_clean['label'] == 2])}
    - 预警数据条数：{len(df_clean[df_clean['label'] == 3])}
    - 危险数据条数：{len(df_clean[df_clean['label'] == 4])}
    """)

    df_clean.to_csv(os.path.join(CONFIG["data_path"], "labeled_hydrology_data.csv"), index=False, encoding="utf-8-sig")
    if df_warning is not None:
        df_warning.to_csv(os.path.join(CONFIG["data_path"], "warning_hydrology_data.csv"), index=False, encoding="utf-8-sig")

    print(f"✅ 标注数据已保存至：{CONFIG['data_path']}/labeled_hydrology_data.csv")
    print(f"✅ 预警数据已保存至：{CONFIG['data_path']}/warning_hydrology_data.csv")
    return df_clean, df_warning

# -------------------------- 2. 数据初始化 --------------------------
def init_hydrology_data():
    os.makedirs(CONFIG["data_path"], exist_ok=True)
    rel_path = os.path.abspath(CONFIG["relation_data_path"])

    if not os.path.exists(rel_path):
        raise FileNotFoundError(f"❌ 未找到关系文件：{rel_path}")

    df_relation = pd.read_csv(
        rel_path,
        encoding="utf-8-sig",
        comment='#',
        skip_blank_lines=True,
        dtype=str
    )

    required_cols = ["node1", "relation", "node2", "node1_type", "node2_type"]
    missing_cols = [col for col in required_cols if col not in df_relation.columns]
    if missing_cols:
        raise ValueError(f"❌ 列名缺失：{missing_cols}")

    df_relation = df_relation.fillna("")
    for col in required_cols:
        df_relation[col] = df_relation[col].str.strip()

    df_relation = df_relation[
        (df_relation['node1'] != '') &
        (df_relation['node2'] != '') &
        (df_relation['relation'] != '')
        ].drop_duplicates()

    df_monitor = None
    df_warning = None
    mon_path = os.path.abspath(CONFIG["monitor_data_path"])
    if os.path.exists(mon_path):
        try:
            df_monitor = pd.read_csv(mon_path, encoding="utf-8-sig")
            required_monitor_cols = ["datetime", "water_level", "velocity", "water_temp"]
            missing_monitor_cols = [col for col in required_monitor_cols if col not in df_monitor.columns]
            if missing_monitor_cols:
                print(f"⚠️  监测数据列缺失：{missing_monitor_cols}，跳过监测面板")
                df_monitor = None
            else:
                df_monitor["datetime"] = pd.to_datetime(df_monitor["datetime"], errors='coerce')
                df_monitor = df_monitor.dropna(subset=["datetime"])
                df_monitor, df_warning = process_abnormal_data(df_monitor, CONFIG["core_node"])
        except Exception as e:
            print(f"⚠️  监测数据读取失败：{e}")
            df_monitor = None

    all_nodes = list(set(df_relation['node1']) | set(df_relation['node2']))
    node_relations = {}
    for node in all_nodes:
        out_edges = df_relation[df_relation['node1'] == node][['relation', 'node2', 'node2_type']].values.tolist()
        in_edges = df_relation[df_relation['node2'] == node][['node1', 'relation', 'node1_type']].values.tolist()
        node_relations[node] = {
            "out_edges": out_edges,
            "in_edges": in_edges,
            "type": df_relation[df_relation['node1'] == node]['node1_type'].values[0] if len(
                df_relation[df_relation['node1'] == node]) > 0 else "未知"
        }

    print(f"✅ 数据读取完成：{len(df_relation)}条关系，{len(all_nodes)}个节点")
    return df_relation, df_monitor, node_relations, df_warning

# -------------------------- 3. 构建3D图谱 --------------------------
def build_3d_sphere_graph(df_relation):
    G = nx.DiGraph()
    core_node = CONFIG["core_node"]
    node_layers = {0: {core_node}, 1: set(), 2: set(), 3: set()}

    core_entity_types = ["流域", "县域", "干流", "河流"]
    secondary_entity_types = ["溪流", "山冲", "监测点", "水利工程", "乡镇", "景区", "景点"]

    for _, row in df_relation.iterrows():
        n1, n2, rel, t1, t2 = row["node1"], row["node2"], row["relation"], row["node1_type"], row["node2_type"]
        G.add_node(n1, type=t1, layer=0)
        G.add_node(n2, type=t2, layer=0)
        G.add_edge(n1, n2, label=rel, weight=1.0)

        if n1 == core_node and t2 in core_entity_types:
            node_layers[1].add(n2)
        elif n2 == core_node and t1 in core_entity_types:
            node_layers[1].add(n1)
        elif (n1 in node_layers[1] or n2 in node_layers[1]) and (
                t1 in secondary_entity_types or t2 in secondary_entity_types):
            node_layers[2].update([n1, n2])
        elif t1 in attribute_entity_types or t2 in attribute_entity_types:
            node_layers[3].update([n1, n2])
        else:
            node_layers[2].update([n1, n2])

    for layer, nodes in node_layers.items():
        for node in nodes:
            if node in G.nodes:
                G.nodes[node]["layer"] = layer

    print(
        f"✅ 层级划分完成：核心层{len(node_layers[0])} | 一级层{len(node_layers[1])} | 二级层{len(node_layers[2])} | 三级层{len(node_layers[3])}")
    return G

# -------------------------- 4. 3D可视化（核心修复：JSON配置） --------------------------
def build_3d_visualization(G, df_monitor, node_relations, df_warning=None):
    net = Network(
        directed=True, width="100%", height="100vh",
        bgcolor="#000000", font_color="white", layout=False,
        notebook=False, cdn_resources="remote",
        select_menu=False, filter_menu=False
    )

    color_map = CONFIG["extended_color_map"]
    core_node = CONFIG["core_node"]

    def get_sphere_coords(layer, idx, total):
        if total == 0:
            return 0, 0, 0
        radius = CONFIG["sphere_radius"] + layer * CONFIG["layer_distance"]
        theta = (idx / total) * 2 * np.pi + layer * 0.2
        phi = (layer / 5) * np.pi
        return (
            radius * np.sin(phi) * np.cos(theta),
            radius * np.sin(phi) * np.sin(theta),
            radius * np.cos(phi)
        )

    layer_nodes = {l: [] for l in range(4)}
    for node in G.nodes:
        layer_nodes[G.nodes[node]["layer"]].append(node)
    node_coords = {core_node: (0, 0, 0)}
    for layer in [1, 2, 3]:
        nodes = layer_nodes[layer]
        for idx, node in enumerate(nodes):
            node_coords[node] = get_sphere_coords(layer, idx, len(nodes))

    for node in G.nodes:
        x, y, z = node_coords[node]
        n_type = G.nodes[node]["type"]
        color = color_map.get(n_type, color_map["默认"])

        size = 90 if node == core_node else 52 if n_type == "监测点" else 45 if n_type in ["景点",
                                                                                           "乡镇"] else 30 if n_type in attribute_entity_types else 38

        net.add_node(
            node,
            label=node,
            color=color,
            size=size,
            x=x, y=y, z=z,
            borderWidth=4,
            shadow={"enabled": True, "size": 12},
            font={"size": 14, "face": "Microsoft YaHei", "bold": True},
            title=f"<b>名称</b>：{node}<br><b>类型</b>：{n_type}"
        )

    for u, v, attr in G.edges(data=True):
        weight = 3 if (u == core_node or v == core_node) else 2
        net.add_edge(
            u, v,
            label=attr["label"],
            color="#8899b8",
            width=weight,
            arrows={"to": {"enabled": True, "scaleFactor": 1.2}},
            smooth={"enabled": True, "type": "curvedCW", "roundness": 0.3}
        )

    # ====================== 核心修复：严格符合JSON语法的配置 ======================
    net.set_options("""
    {
      "physics": {
        "enabled": true,
        "barnesHut": {
          "gravitationalConstant": -100000,
          "centralGravity": 0.2,
          "springLength": 250,
          "springConstant": 0.03,
          "damping": 0.5,
          "avoidOverlap": 0.9
        },
        "minVelocity": 0.1
      },
      "interaction": {
        "dragNodes": true,
        "dragView": true,
        "zoomView": true,
        "rotateView": true,
        "tooltipDelay": 100
      },
      "edges": {
        "color": {"inherit": false},
        "smooth": {"type": "curvedCW", "roundness": 0.3},
        "font": {"size": 11, "color": "#ffffff", "face": "Microsoft YaHei"}
      },
      "nodes": {
        "borderWidth": 4,
        "shadow": {"enabled": true, "size": 12},
        "font": {"size": 14, "color": "#ffffff", "bold": true, "face": "Microsoft YaHei"}
      }
    }
    """)

    warning_panel = ""
    if df_warning is not None and not df_warning.empty:
        latest_warnings = df_warning.tail(10).copy()
        latest_warnings["datetime"] = latest_warnings["datetime"].dt.strftime("%Y-%m-%d %H:%M")
        json_warnings = json.dumps(latest_warnings[["datetime", "water_level", "velocity", "warning_level", "label"]].to_dict('records'), ensure_ascii=False)
        warning_panel = f'''
        <div style="position: fixed; top: 70px; left: 20px; z-index: 9997; background: #1e293b; padding: 15px; border-radius: 10px; color: white; font-family: Microsoft YaHei; width: 380px; max-height: 30vh; overflow-y: auto; box-shadow: 0 0 20px rgba(0,0,0,0.5);">
          <h4 style="margin:0 0 10px 0; color: #ef4444; font-size:16px;">🚨 水文预警信息（LSTM标注）</h4>
          <div id="warning-data" style="max-height: 220px; overflow-y: auto; font-size:11px;"></div>
        </div>
        <script>
          const warningData = {json_warnings};
          let warningHtml = '<table style="width:100%; border-collapse:collapse;">';
          warningHtml += '<tr style="background:#991b1b;"><th style="padding:5px; font-size:11px; color:white;">时间</th><th style="padding:5px; font-size:11px; color:white;">水位(m)</th><th style="padding:5px; font-size:11px; color:white;">流速(m/s)</th><th style="padding:5px; font-size:11px; color:white;">预警级别</th><th style="padding:5px; font-size:11px; color:white;">LSTM标签</th></tr>';
          warningData.forEach((item, idx) => {{
            let bg = '#0e7490';
            if (item.warning_level === 'warning') bg = '#d97706';
            if (item.warning_level === 'danger') bg = '#b91c1c';
            const levelText = {{
              'mild': '轻微异常',
              'warning': '预警级别',
              'danger': '危险级别',
              'none': '正常'
            }}[item.warning_level] || '正常';
            warningHtml += `<tr style="background:${{bg}}; color:white;"><td style="padding:4px; text-align:center; font-size:10px;">${{item.datetime}}</td><td style="padding:4px; text-align:center; font-size:10px;">${{item.water_level?.toFixed(2)||'N/A'}}</td><td style="padding:4px; text-align:center; font-size:10px;">${{item.velocity?.toFixed(2)||'N/A'}}</td><td style="padding:4px; text-align:center; font-size:10px; font-weight:bold;">${{levelText}}</td><td style="padding:4px; text-align:center; font-size:10px; font-weight:bold;">${{item.label}}</td></tr>`;
          }});
          warningHtml += '</table>';
          document.getElementById('warning-data').innerHTML = warningHtml;
        </script>
        '''

    search_bar = '''
    <div style="position: fixed; top: 0; left: 0; width: 100%; z-index: 9999; background: #f8f9fa; padding: 12px 20px; box-shadow: 0 2px 15px rgba(0,0,0,0.2); display: flex; align-items: center; gap: 15px; box-sizing: border-box;">
      <div style="font-size: 18px; font-weight: bold; color: #2c3e50; font-family: Microsoft YaHei;">🔍 阳朔水文知识图谱搜索</div>
      <input 
        type="text" 
        id="search-input" 
        placeholder="输入节点名（如：遇龙河、葡萄河）..." 
        style="flex: 1; padding: 10px 15px; border: 2px solid #ddd; border-radius: 8px; font-size: 14px; font-family: Microsoft YaHei; outline: none;"
      >
      <button id="search-btn" style="padding: 10px 25px; background: #06d6a0; border: none; border-radius: 8px; color: white; font-size: 14px; font-weight: bold; cursor: pointer; transition: 0.2s;">搜索</button>
      <button id="clear-btn" style="padding: 10px 25px; background: #ff7aa2; border: none; border-radius: 8px; color: white; font-size: 14px; font-weight: bold; cursor: pointer; transition: 0.2s;">清除</button>
    </div>
    '''

    info_panel = '''
    <div id="info-panel" style="position: fixed; top: 70px; right: 20px; z-index: 9998; background: #1e293b; padding: 20px; border-radius: 10px; color: white; font-family: Microsoft YaHei; width: 380px; max-height: 50vh; overflow-y: auto; display: none; box-shadow: 0 0 20px rgba(0,0,0,0.5);">
      <h3 id="panel-title" style="margin: 0 0 20px 0; color: #06d6a0; font-size: 20px; border-bottom: 2px solid #06d6a0; padding-bottom: 10px;">📋 节点详情</h3>
      <div id="panel-content" style="font-size: 15px; line-height: 2;"></div>
    </div>
    '''

    control_panel = '''
    <div style="position: fixed; bottom: 20px; left: 20px; z-index: 9998; background: #1e293b; padding: 15px; border-radius: 10px; color: white; font-family: Microsoft YaHei; width: 260px; box-shadow: 0 0 20px rgba(0,0,0,0.5);">
      <h4 style="margin:0 0 10px 0; color: #06d6a0; font-size:16px;">🎡 3D图谱控制</h4>
      <button id="rotate-btn" style="width:100%; padding:8px; margin-bottom:8px; background:#06d6a0; border:none; border-radius:6px; color:white; font-size:12px; cursor:pointer;">暂停/继续旋转</button>
      <button id="reset-btn" style="width:100%; padding:8px; margin-bottom:8px; background:#ff7aa2; border:none; border-radius:6px; color:white; font-size:12px; cursor:pointer;">重置视角</button>
      <div style="display:flex; gap:5px; margin-bottom:8px;">
        <button id="zoom-in-btn" style="flex:1; padding:8px; background:#48cae4; border:none; border-radius:6px; color:white; font-size:12px; cursor:pointer;">放大</button>
        <button id="zoom-out-btn" style="flex:1; padding:8px; background:#48cae4; border:none; border-radius:6px; color:white; font-size:12px; cursor:pointer;">缩小</button>
      </div>
      <div style="font-size:11px; color:#94a3b8;">
        🖱️ 拖拽=旋转 | 滚轮=缩放 | 点击节点=高亮
      </div>
    </div>
    '''

    monitor_panel = ""
    if df_monitor is not None and not df_monitor.empty:
        latest = df_monitor.iloc[-24:].copy()
        latest["datetime"] = latest["datetime"].dt.strftime("%Y-%m-%d %H:%M")
        json_monitor = json.dumps(latest[["datetime", "water_level", "velocity", "water_temp", "label"]].to_dict('records'), ensure_ascii=False)
        monitor_panel = f'''
        <div style="position: fixed; bottom: 20px; right: 20px; z-index: 9997; background: #1e293b; padding: 15px; border-radius: 10px; color: white; font-family: Microsoft YaHei; width: 380px; max-height: 30vh; overflow-y: auto; box-shadow: 0 0 20px rgba(0,0,0,0.5);">
          <h4 style="margin:0 0 10px 0; color: #06d6a0; font-size:16px;">📊 水文监测数据（带LSTM标签）</h4>
          <div id="monitor-data" style="max-height: 220px; overflow-y: auto; font-size:11px;"></div>
        </div>
        <script>
          const monitorData = {json_monitor};
          let monitorHtml = '<table style="width:100%; border-collapse:collapse;">';
          monitorHtml += '<tr style="background:#0891b2;"><th style="padding:5px; font-size:11px; color:white;">时间</th><th style="padding:5px; font-size:11px; color:white;">水位(m)</th><th style="padding:5px; font-size:11px; color:white;">流速(m/s)</th><th style="padding:5px; font-size:11px; color:white;">水温(℃)</th><th style="padding:5px; font-size:11px; color:white;">LSTM标签</th></tr>';
          monitorData.forEach((item, idx) => {{
            const bg = idx % 2 === 0 ? '#0e7490' : '#065f46';
            const textColor = 'white';
            monitorHtml += `<tr style="background:${{bg}}; color:${{textColor}};"><td style="padding:4px; text-align:center; font-size:10px;">${{item.datetime}}</td><td style="padding:4px; text-align:center; font-size:10px;">${{item.water_level?.toFixed(2)||'N/A'}}</td><td style="padding:4px; text-align:center; font-size:10px;">${{item.velocity?.toFixed(2)||'N/A'}}</td><td style="padding:4px; text-align:center; font-size:10px;">${{item.water_temp?.toFixed(1)||'N/A'}}</td><td style="padding:4px; text-align:center; font-size:10px; font-weight:bold;">${{item.label}}</td></tr>`;
          }});
          monitorHtml += '</table>';
          document.getElementById('monitor-data').innerHTML = monitorHtml;
        </script>'''

    node_relations_json = json.dumps(node_relations, ensure_ascii=False)
    core_script = f'''
    <script>
      const NODE_RELATIONS = {node_relations_json};
      const CORE_NODE = "{core_node}";
      let isRotating = true;
      let rotateInterval;
      let networkInstance = null;

      function getNetworkInstance() {{
        for (let key in window) {{
          if (window[key]) {{
            if (window[key].constructor && 
                (window[key].constructor.name === 'Network' || 
                 window[key].constructor.name === 'VisNetwork' ||
                 window[key].__proto__.constructor.name === 'Network')) {{
              return window[key];
            }}
            if (window[key].body && window[key].body.data && window[key].body.data.nodes) {{
              return window[key];
            }}
          }}
        }}
        return null;
      }}

      function initNetwork() {{
        networkInstance = getNetworkInstance();
        if (networkInstance) {{
          console.log("✅ 成功获取图谱实例");
          initAllEvents();
          startRotate(networkInstance);
        }} else {{
          let retryCount = 0;
          const retryTimer = setInterval(() => {{
            networkInstance = getNetworkInstance();
            if (networkInstance || retryCount >= 10) {{
              clearInterval(retryTimer);
              if (networkInstance) {{
                console.log("✅ 重试后获取图谱实例成功");
                initAllEvents();
                startRotate(networkInstance);
              }} else {{
                console.warn("⚠️  未找到图谱实例，但不影响UI显示");
              }}
            }}
            retryCount++;
          }}, 200);
        }}
      }}

      function initAllEvents() {{
        document.getElementById('search-btn').onclick = () => searchNode();
        document.getElementById('clear-btn').onclick = () => clearSearch();
        document.getElementById('search-input').addEventListener('keypress', function(e) {{
          if (e.key === 'Enter') searchNode();
        }});

        document.getElementById('rotate-btn').onclick = function() {{
          isRotating = !isRotating;
          this.textContent = isRotating ? '暂停/继续旋转' : '已暂停旋转';
        }};
        document.getElementById('reset-btn').onclick = () => {{
          if (networkInstance) {{
            networkInstance.moveTo({{ position: {{x:0,y:0}}, scale:0.8, angle:0, animation:true }});
          }}
        }};
        document.getElementById('zoom-in-btn').onclick = () => {{
          if (networkInstance) networkInstance.setScale(networkInstance.getScale() * 1.2);
        }};
        document.getElementById('zoom-out-btn').onclick = () => {{
          if (networkInstance) networkInstance.setScale(networkInstance.getScale() * 0.8);
        }};

        networkInstance.on('click', function(params) {{
          if (params.nodes.length > 0 && networkInstance) {{
            const targetNode = params.nodes[0];
            networkInstance.body.data.edges.forEach(edge => {{
              networkInstance.body.data.edges.update({{ id: edge.id, color: "#8899b8", width: 2 }});
            }});
            networkInstance.getConnectedEdges(targetNode).forEach(edgeId => {{
              networkInstance.body.data.edges.update({{ id: edgeId, color: "#06d6a0", width: 4 }});
            }});
            showNodeInfo(targetNode);
          }}
        }});
      }}

      function searchNode() {{
        if (!networkInstance) {{
          alert("⚠️  图谱实例未加载完成，请稍等1秒再试！");
          return;
        }}
        const keyword = document.getElementById('search-input').value.trim();
        if (!keyword) {{
          alert("请输入节点名称（如：遇龙河）！");
          return;
        }}

        const matchedNodes = Object.keys(NODE_RELATIONS).filter(node => 
          node.toLowerCase().includes(keyword.toLowerCase())
        );

        if (matchedNodes.length === 0) {{
          alert(`未找到包含"${{keyword}}"的节点！`);
          document.getElementById('info-panel').style.display = 'none';
          return;
        }}

        const targetNode = matchedNodes.find(n => n === keyword) || matchedNodes[0];

        networkInstance.body.data.nodes.forEach(node => {{
          networkInstance.body.data.nodes.update({{
            id: node.id,
            borderWidth: 0,
            opacity: 0.3
          }});
        }});
        networkInstance.body.data.edges.forEach(edge => {{
          networkInstance.body.data.edges.update({{
            id: edge.id,
            color: "#8899b8",
            width: 2,
            opacity: 0.1
          }});
        }});

        networkInstance.body.data.nodes.update({{
          id: targetNode,
          borderWidth: 5,
          borderColor: "#06d6a0",
          opacity: 1
        }});

        const relatedEdges = networkInstance.getConnectedEdges(targetNode);
        relatedEdges.forEach(edgeId => {{
          networkInstance.body.data.edges.update({{
            id: edgeId,
            color: "#06d6a0",
            width: 4,
            opacity: 1
          }});
        }});

        const nodePos = networkInstance.getPositions([targetNode])[targetNode];
        networkInstance.moveTo({{
          position: {{ x: nodePos.x, y: nodePos.y }},
          scale: 1.8,
          animation: {{ duration: 1200, easingFunction: "easeInOutQuad" }}
        }});

        showNodeInfo(targetNode);
      }}

      function clearSearch() {{
        if (!networkInstance) return;
        document.getElementById('search-input').value = "";
        document.getElementById('info-panel').style.display = 'none';

        networkInstance.body.data.nodes.forEach(node => {{
          networkInstance.body.data.nodes.update({{
            id: node.id,
            borderWidth: 0,
            opacity: 1
          }});
        }});
        networkInstance.body.data.edges.forEach(edge => {{
          networkInstance.body.data.edges.update({{
            id: edge.id,
            color: "#8899b8",
            width: 2,
            opacity: 1
          }});
        }});

        networkInstance.moveTo({{ position: {{x:0,y:0}}, scale:0.8, angle:0, animation:true }});
      }}

      function showNodeInfo(nodeName) {{
        const nodeData = NODE_RELATIONS[nodeName];
        if (!nodeData) return;

        let infoHtml = `
          <div style="margin-bottom: 20px; padding: 10px; background: #273447; border-radius: 8px;">
            <span style="color: #06d6a0; font-weight: bold;">节点名称：</span>${{nodeName}}<br>
            <span style="color: #06d6a0; font-weight: bold;">节点类型：</span>${{nodeData.type}}<br>
            <span style="color: #06d6a0; font-weight: bold;">关联关系总数：</span>${{nodeData.in_edges.length + nodeData.out_edges.length}}条
          </div>
        `;

        if (nodeData.in_edges.length > 0) {{
          infoHtml += `<div style="margin-bottom: 15px;">
            <span style="color: #f59e0b; font-weight: bold;">🔶 汇入/关联到该节点的实体（${{nodeData.in_edges.length}}条）：</span><br>
          `;
          nodeData.in_edges.forEach(item => {{
            const [fromNode, relation, fromType] = item;
            infoHtml += `<div style="padding-left: 15px; margin-top: 5px;">• <b>${{fromNode}}</b>（${{fromType}}） → <span style="color: #06d6a0;">${{relation}}</span></div>`;
          }});
          infoHtml += `</div>`;
        }}

        if (nodeData.out_edges.length > 0) {{
          infoHtml += `<div>
            <span style="color: #38bdf8; font-weight: bold;">🔷 该节点汇入/关联的实体（${{nodeData.out_edges.length}}条）：</span><br>
          `;
          nodeData.out_edges.forEach(item => {{
            const [relation, toNode, toType] = item;
            infoHtml += `<div style="padding-left: 15px; margin-top: 5px;">• <span style="color: #06d6a0;">${{relation}}</span> → <b>${{toNode}}</b>（${{toType}}）</div>`;
          }});
          infoHtml += `</div>`;
        }}

        document.getElementById('panel-title').innerText = `📋 节点详情：${{nodeName}}`;
        document.getElementById('panel-content').innerHTML = infoHtml;
        document.getElementById('info-panel').style.display = 'block';
      }}

      function startRotate(network) {{
        rotateInterval = setInterval(() => {{
          if (isRotating && network) {{
            network.moveTo({{
              angle: network.getViewAngle() + 0.008,
              animation: {{ duration: 50, easingFunction: "linear" }}
            }});
          }}
        }}, 50);
      }}

      document.addEventListener('DOMContentLoaded', function() {{
        setTimeout(initNetwork, 100);
      }});
    </script>
    '''

    final_html = net.generate_html()
    final_html = final_html.replace(
        "</body>",
        search_bar + info_panel + control_panel + warning_panel + monitor_panel + core_script + "</body>"
    )

    with open(CONFIG["graph_html"], "w", encoding="utf-8") as f:
        f.write(final_html)

    print(f"✅ 修复版图谱已生成：{os.path.abspath(CONFIG['graph_html'])}")

# -------------------------- 5. 主流程 --------------------------
def main():
    print("📊 开始构建阳朔水文3D知识图谱（适配LSTM标注版）...")
    try:
        df_relation, df_monitor, node_relations, df_warning = init_hydrology_data()
        G = build_3d_sphere_graph(df_relation)
        build_3d_visualization(G, df_monitor, node_relations, df_warning)
        print("\n🎉 生成成功！")
        print("🔍 搜索功能保留原有逻辑，可正常使用！")
        print("📊 监测面板新增LSTM标签列，供模型训练！")
        print("🚨 异常数据已标注并保存，可直接读取训练LSTM！")
    except Exception as e:
        print(f"\n❌ 执行失败：{str(e)}")
        import traceback
        traceback.print_exc()
        exit(1)

# -------------------------- 6. 依赖安装与执行 --------------------------
if __name__ == "__main__":
    required_packages = ["pandas", "numpy", "networkx", "pyvis"]
    for pkg in required_packages:
        try:
            __import__(pkg)
        except ImportError:
            print(f"📦 安装{pkg}...")
            os.system(f"pip install {pkg} -i https://pypi.tuna.tsinghua.edu.cn/simple --upgrade")

    main()