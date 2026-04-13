"""
英文单词验证模块
用于验证识别出的字符序列是否构成有效的英文单词
"""

def load_english_dictionary():
    """加载英文词典用于验证识别结果"""
    # 常见英文单词列表，可以扩展更多单词
    common_words = {
        'A', 'I', 'AM', 'IS', 'AN', 'AT', 'TO', 'IT', 'HE', 'WE', 'US', 'BY', 
        'ON', 'IN', 'OF', 'OR', 'AS', 'BE', 'IF', 'MY', 'GO', 'NO', 'SO', 'UP',
        'AND', 'THE', 'FOR', 'ARE', 'BUT', 'NOT', 'YOU', 'ALL', 'CAN', 'HER',
        'WAS', 'ONE', 'OUR', 'OUT', 'DAY', 'GET', 'HAS', 'HIM', 'HIS', 'HOW',
        'ITS', 'LET', 'MAN', 'MAY', 'NEW', 'NOW', 'OLD', 'SEE', 'TWO', 'WHO',
        'BOY', 'DAD', 'EAT', 'END', 'MOM', 'RUN', 'SAY', 'SIR', 'TRY', 'WAY',
        'BAD', 'BIG', 'CAR', 'CAT', 'DOG', 'FAR', 'FUN', 'GOD', 'GOT', 'GUY',
        'HOT', 'JOB', 'KEY', 'LAW', 'LOW', 'MAP', 'MUD', 'NAP', 'NET', 'NUT',
        'OIL', 'OLD', 'OWN', 'PAL', 'PEN', 'PIG', 'RAT', 'RED', 'RIB', 'ROW',
        'SAD', 'SET', 'SUN', 'TAX', 'TOP', 'WAR', 'WET', 'YES', 'YET', 'ZIP',
        'ACE', 'AIM', 'AIR', 'ANT', 'ARM', 'ART', 'ASH', 'ATE', 'AWAY', 'BABY',
        'BACK', 'BALL', 'BAND', 'BANK', 'BARN', 'BASE', 'BATH', 'BEACH', 'BEAR',
        'BEAT', 'BED', 'BEE', 'BELIEVE', 'BELL', 'BIRD', 'BIRTH', 'BIT', 'BITE',
        'BLACK', 'BLANK', 'BLIND', 'BLOCK', 'BLUE', 'BOARD', 'BOAT', 'BODY', 'BONE',
        'BOOK', 'BORN', 'BOTH', 'BOWL', 'BOX', 'BRAIN', 'BRAND', 'BREAD', 'BREAK',
        'BREATH', 'BRING', 'BROTHER', 'BROWN', 'BUILD', 'BURN', 'BUS', 'BUY', 'BYE',
        'CALL', 'CAME', 'CAMP', 'CARD', 'CARE', 'CASE', 'CASH', 'CAST', 'CAT',
        'CATCH', 'CAUSE', 'CELL', 'CENT', 'CHIEF', 'CHILD', 'CHIP', 'CITY', 'CLUB',
        'COFFEE', 'COME', 'COOK', 'COPY', 'COST', 'COUNT', 'COUNTRY', 'COURSE', 'CUT',
        'DARK', 'DATE', 'DAUGHTER', 'DAY', 'DEAD', 'DEAR', 'DEEP', 'DOCTOR', 'DOOR',
        'DOWN', 'DRAW', 'DREAM', 'DRIVE', 'DROP', 'EACH', 'EAR', 'EARTH', 'EAST',
        'EASY', 'EAT', 'EDGE', 'ELSE', 'END', 'EVEN', 'EVERY', 'EYE', 'FACE',
        'FACT', 'FAIR', 'FALL', 'FAMILY', 'FAR', 'FARM', 'FAST', 'FATHER', 'FEAR',
        'FEEL', 'FEET', 'FEW', 'FIELD', 'FIGHT', 'FIND', 'FINE', 'FIRE', 'FISH',
        'FIVE', 'FOOD', 'FOOT', 'FOR', 'FORM', 'FOUND', 'FREE', 'FRONT', 'GAME',
        'GARDEN', 'GAS', 'GAVE', 'GET', 'GIANT', 'GIRL', 'GIVE', 'GLASS', 'GO',
        'GOD', 'GOLD', 'GOOD', 'GOT', 'GROUP', 'GROW', 'GUN', 'HAIR', 'HALF',
        'HALL', 'HAND', 'HAPPY', 'HARD', 'HAS', 'HEAD', 'HEALTH', 'HEAR', 'HEART',
        'HEAT', 'HELP', 'HERE', 'HERO', 'HIGH', 'HILL', 'HIM', 'HIS', 'HOLD',
        'HOLE', 'HOME', 'HOPE', 'HOT', 'HOUSE', 'HOW', 'HUNDRED', 'HURT', 'IDEA',
        'IF', 'INCH', 'INFO', 'INSIDE', 'INTO', 'IRON', 'ITEM', 'ITS', 'JOIN',
        'JUMP', 'JUST', 'KEEP', 'KID', 'KILL', 'KIND', 'KITCHEN', 'KNOW', 'LAB',
        'LACK', 'LADY', 'LAND', 'LARGE', 'LAST', 'LATE', 'LAW', 'LEAD', 'LEFT',
        'LEG', 'LESS', 'LET', 'LETTER', 'LEVEL', 'LIE', 'LIFE', 'LIGHT', 'LIKE',
        'LINE', 'LIST', 'LIVE', 'LONG', 'LOOK', 'LORD', 'LOSE', 'LOSS', 'LOT',
        'LOVE', 'MADE', 'MAIN', 'MAKE', 'MAN', 'MANY', 'MARK', 'MARRY', 'MAY',
        'MEAL', 'MEAN', 'MEET', 'MONEY', 'MONTH', 'MORE', 'MOST', 'MOVE', 'MUCH',
        'MUSIC', 'MUST', 'NAME', 'NATION', 'NATURE', 'NEAR', 'NEED', 'NEVER',
        'NEW', 'NEXT', 'NICE', 'NIGHT', 'NONE', 'NOTE', 'NOTHING', 'NOW', 'NUMBER',
        'OCEAN', 'OF', 'OFF', 'OIL', 'OLD', 'ON', 'ONLY', 'OPEN', 'OR', 'ORDER',
        'OTHER', 'OUT', 'OVER', 'PACK', 'PAGE', 'PAPER', 'PART', 'PASS', 'PATH',
        'PAY', 'PERIOD', 'PERSON', 'PHONE', 'PIECE', 'PLACE', 'PLAN', 'PLANT', 'PLAY',
        'POINT', 'POUND', 'POWER', 'PRESS', 'PROBLEM', 'PUT', 'QUEEN', 'QUESTION',
        'QUICK', 'RADIO', 'RAIN', 'RANK', 'RATE', 'RAY', 'READ', 'READY', 'REAL',
        'REASON', 'RED', 'REST', 'RIGHT', 'RING', 'RISK', 'ROAD', 'ROCK', 'ROOM',
        'ROOT', 'ROSE', 'ROUND', 'RULE', 'RUN', 'SAFE', 'SALT', 'SAME', 'SAND',
        'SAVE', 'SAY', 'SCHOOL', 'SCIENCE', 'SCORE', 'SEA', 'SEASON', 'SEE', 'SEEM',
        'SELL', 'SEND', 'SENT', 'SET', 'SHIP', 'SHOP', 'SHOT', 'SHOW', 'SIDE',
        'SIGN', 'SIMPLE', 'SINCE', 'SING', 'SIR', 'SISTER', 'SITE', 'SIX', 'SIZE',
        'SKY', 'SLEEP', 'SLIDE', 'SMALL', 'SNOW', 'SO', 'SOAP', 'SOCIAL', 'SOFT',
        'SOME', 'SON', 'SONG', 'SORT', 'SOUND', 'SOUTH', 'SPACE', 'SPEAK', 'SPECIES',
        'SPEED', 'SPEND', 'SPIRIT', 'SPORT', 'SPOT', 'STAFF', 'STAGE', 'STAR', 'START',
        'STATE', 'STATION', 'STAY', 'STEP', 'STORY', 'STREET', 'STRONG', 'SUCH', 'SUN',
        'SYSTEM', 'TABLE', 'TAKE', 'TALK', 'TAX', 'TEA', 'TEAM', 'TELL', 'TEMPERATURE',
        'TEST', 'THAN', 'THAT', 'THE', 'THEIR', 'THEM', 'THEN', 'THEY', 'THING',
        'THINK', 'THIS', 'THOSE', 'THREE', 'THROUGH', 'TIME', 'TO', 'TOGETHER', 'TOMORROW',
        'TONIGHT', 'TOO', 'TOOL', 'TOP', 'TOTAL', 'TOUCH', 'TOWER', 'TOWN', 'TRACK',
        'TRADE', 'TRAIN', 'TREE', 'TRIAL', 'TRIP', 'TROUBLE', 'TRUE', 'TRUTH', 'TYPE',
        'UNIT', 'UP', 'USE', 'VALUE', 'VIDEO', 'VIEW', 'VOICE', 'WAIT', 'WALK',
        'WALL', 'WAR', 'WARM', 'WASH', 'WATCH', 'WATER', 'WAY', 'WE', 'WEATHER',
        'WEEK', 'WEST', 'WHAT', 'WHEN', 'WHERE', 'WHICH', 'WHITE', 'WHO', 'WHY',
        'WIFE', 'WILL', 'WIN', 'WIND', 'WINDOW', 'WINE', 'WINTER', 'WISH', 'WITH',
        'WOMAN', 'WONDER', 'WOOD', 'WORD', 'WORK', 'WORLD', 'WORRY', 'WORTH', 'WOULD',
        'WRITE', 'WRONG', 'YEAR', 'YES', 'YET', 'YOU', 'YOUNG', 'YOUR', 'ZERO',
        # 添加更多常见英文单词
        'HELLO', 'WORLD', 'PEOPLE', 'WATER', 'BECAUSE', 'FRIEND', 'AMERICA', 'FAMILY', 'SCHOOL', 'STUDENT',
        'WORK', 'LIFE', 'HOUSE', 'PLACE', 'WOMEN', 'MONEY', 'STUFF', 'THING', 'KIND', 'LOT',
        'LITTLE', 'EVERYTHING', 'FOLLOWING', 'GREAT', 'GROUP', 'HELP', 'HOME', 'IMPORTANT', 'INFO',
        'INTERNATIONAL', 'JOB', 'KNOWLEDGE', 'LANGUAGE', 'LARGE', 'LOCAL', 'MAJOR', 'MAKER', 'MAN',
        'MARKET', 'MEDIA', 'MEMBER', 'MESSAGE', 'MONEY', 'MONTH', 'MOTHER', 'MOVIE', 'MUSIC', 'NAME',
        'NATIONAL', 'NEWS', 'NIGHT', 'NUMBER', 'PART', 'PARTICULAR', 'PERSON', 'PHONE', 'PHOTO', 'PICTURE',
        'PLACE', 'POINT', 'POLICY', 'POSITION', 'POWER', 'PROBLEM', 'PRODUCT', 'PROGRAM', 'PROJECT', 'QUESTION',
        'RIGHT', 'ROOM', 'SCHOOL', 'SERVICE', 'SHOP', 'SHORT', 'SHOW', 'SIDE', 'SMALL', 'SOCIETY',
        'SOFTWARE', 'SOMEONE', 'SOUND', 'SPECIAL', 'STAFF', 'START', 'STATE', 'STORY', 'STUDENT', 'SYSTEM',
        'TABLE', 'TEAM', 'TECHNOLOGY', 'TELEPHONE', 'TERM', 'THING', 'TIME', 'TITLE', 'TODAY', 'TOGETHER',
        'TOP', 'TOTAL', 'TOWN', 'TRIAL', 'TYPE', 'UNDER', 'UNIT', 'USER', 'VALUE', 'VERSION', 'VIDEO',
        'VIEW', 'VOICE', 'WANT', 'WAY', 'WEEK', 'WOMAN', 'WORLD', 'YOUNG', 'ZONE'
    }
    return common_words


def validate_word_recognition(recognized_chars, dictionary=None):
    """
    验证识别的字符组合是否为有效英文单词
    :param recognized_chars: 识别出的字符列表
    :param dictionary: 英文词典集合
    :return: (word, is_valid, confidence)
    """
    if dictionary is None:
        dictionary = load_english_dictionary()
    
    word = ''.join(recognized_chars).upper()
    
    # 检查完整单词
    if word in dictionary:
        return word, True, 1.0
    
    # 检查是否至少是3个字母以上的单词
    if len(word) >= 3:
        # 检查是否为常见后缀
        suffixes = ['ING', 'ED', 'ER', 'EST', 'LY', 'ES', 'TION', 'SION', 'MENT']
        for suffix in suffixes:
            if word.endswith(suffix):
                base_word = word[:-len(suffix)]
                if len(base_word) >= 2 and base_word in dictionary:
                    return word, True, 0.8
        
        # 检查是否为常见前缀
        prefixes = ['UN', 'RE', 'PRE', 'DIS', 'OVER', 'UNDER', 'OUT', 'UP']
        for prefix in prefixes:
            if word.startswith(prefix):
                base_word = word[len(prefix):]
                if len(base_word) >= 2 and base_word in dictionary:
                    return word, True, 0.8
    
    # 对于短词（2-3个字母），检查是否在常见短词中
    if 2 <= len(word) <= 3:
        short_words = {'IT', 'IS', 'IN', 'ON', 'AT', 'TO', 'OF', 'HE', 'WE', 'US', 'BY', 
                      'AM', 'AN', 'IF', 'MY', 'GO', 'NO', 'SO', 'UP', 'HI', 'OK', 'OH',
                      'OR', 'AS', 'BE', 'DO', 'TV', 'CD', 'OK', 'PC', 'UK', 'US', 'EU'}
        if word in short_words:
            return word, True, 0.9
    
    # 返回最可能的结果
    return word, False, 0.5


def calculate_word_confidence(individual_confidences, is_valid_word):
    """
    根据字符置信度和单词有效性计算整体置信度
    :param individual_confidences: 各字符的置信度列表
    :param is_valid_word: 是否为有效单词
    :return: 调整后的置信度
    """
    avg_char_confidence = sum(individual_confidences) / len(individual_confidences) if individual_confidences else 0
    
    if is_valid_word:
        # 如果是有效单词，略微提升置信度
        adjusted_confidence = min(avg_char_confidence * 1.1, 1.0)
    else:
        # 如果不是有效单词，降低置信度
        adjusted_confidence = avg_char_confidence * 0.7
    
    return adjusted_confidence