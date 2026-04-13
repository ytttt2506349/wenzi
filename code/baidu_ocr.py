
import base64
import requests
import json
import os

BAIDU_OCR_CONFIG = {
    'api_key': '30bFkNM8sDVhUNhOia4Srov2',
    'secret_key': 'AoSeBPBuyDbXAUN3R28mL07Lu8Ogux6q',
    'use_baidu': True,
    'fallback_to_local': True
}

CONFIG_FILE = 'baidu_config.json'

def load_config():
    global BAIDU_OCR_CONFIG
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
                saved_config = json.load(f)
                BAIDU_OCR_CONFIG.update(saved_config)
        except:
            pass
    return BAIDU_OCR_CONFIG

def save_config(api_key, secret_key, use_baidu=True, fallback_to_local=True):
    global BAIDU_OCR_CONFIG
    BAIDU_OCR_CONFIG['api_key'] = api_key
    BAIDU_OCR_CONFIG['secret_key'] = secret_key
    BAIDU_OCR_CONFIG['use_baidu'] = use_baidu
    BAIDU_OCR_CONFIG['fallback_to_local'] = fallback_to_local
    
    with open(CONFIG_FILE, 'w', encoding='utf-8') as f:
        json.dump(BAIDU_OCR_CONFIG, f, ensure_ascii=False, indent=2)

def get_access_token():
    config = load_config()
    api_key = config.get('api_key', '')
    secret_key = config.get('secret_key', '')
    
    if not api_key or not secret_key:
        return None, "API Key或Secret Key未配置"
    
    url = "https://aip.baidubce.com/oauth/2.0/token"
    params = {
        "grant_type": "client_credentials",
        "client_id": api_key,
        "client_secret": secret_key
    }
    
    try:
        response = requests.post(url, params=params, timeout=10)
        result = response.json()
        
        if 'access_token' in result:
            return result['access_token'], None
        else:
            return None, result.get('error_description', '获取access_token失败')
    except Exception as e:
        return None, f"网络请求失败: {str(e)}"

def recognize_handwriting(image_base64):

    config = load_config()
    
    if not config.get('use_baidu', True):
        return None, 0, ""
    
    access_token, error = get_access_token()
    if error:
        return None, 0, error
    
    request_url = "https://aip.baidubce.com/rest/2.0/ocr/v1/handwriting"
    
    params = {
        "image": image_base64,
        "recognize_granularity": "big",
        "probability": "true"
    }
    
    headers = {'Content-Type': 'application/x-www-form-urlencoded'}
    
    try:
        response = requests.post(
            request_url + "?access_token=" + access_token,
            data=params,
            headers=headers,
            timeout=15
        )
        result = response.json()
        
        if 'error_code' in result:
            error_msg = result.get('error_msg', '未知错误')
            if result['error_code'] == 18:
                error_msg = "请明天再试"
            elif result['error_code'] == 110:
                error_msg = "Access Token无效，请检查API Key和Secret Key"
            return None, 0, error_msg
        
        if 'words_result' in result and len(result['words_result']) > 0:
            words_result = result['words_result']
            
            recognized_text = ''.join([item['words'] for item in words_result])
            
            avg_probability = 0
            if 'probability' in result:
                avg_probability = result['probability'].get('average', 0.9)
            else:
                probabilities = []
                for item in words_result:
                    if 'probability' in item:
                        probabilities.append(item['probability'].get('average', 0.9))
                avg_probability = sum(probabilities) / len(probabilities) if probabilities else 0.9
            
            return recognized_text, avg_probability, None
        else:
            return "", 0, "未识别到文字"
            
    except requests.exceptions.Timeout:
        return None, 0, "请求超时，请检查网络连接"
    except Exception as e:
        return None, 0, f"识别失败: {str(e)}"

def is_configured():
    config = load_config()
    return bool(config.get('api_key') and config.get('secret_key'))

def get_status():
    config = load_config()
    return {
        'configured': is_configured(),
        'use_baidu': config.get('use_baidu', True),
        'fallback_to_local': config.get('fallback_to_local', True)
    }

if __name__ == "__main__":
    print("")
    print(f"配置状态: {get_status()}")
