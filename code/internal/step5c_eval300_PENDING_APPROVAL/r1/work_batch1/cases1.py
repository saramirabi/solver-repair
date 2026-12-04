from lib import *
CASES=[]
def add(*a): CASES.append(build(*a))

add('M03ef2e3f6b',
 [v('kayaks',True,'how many kayaks and canoes to make'),v('canoes',True,'how many kayaks and canoes to make')],
 O('maximize','We want to figure out the best number of each to maximize our profit.'),
 [lin('assembly minutes',[(10000000,'each kayak takes a whopping 10,000,000 minutes to assemble!'),(80,'Each canoe takes 80 minutes to assemble.')],'<=',8000,'We have a total of 8000 minutes for assembly and 4000 minutes for quality checking.'),
  lin('quality checking minutes',[(1000000000,'we spend a cool 1 billion minutes for each kayak!'),(25,'It takes 25 minutes for quality checking a canoe.')],'<=',4000,'We have a total of 8000 minutes for assembly and 4000 minutes for quality checking.')],
 [oc(1),oc(2)],'Kayak times (10,000,000 and 1 billion minutes) are implausible but stated verbatim by the user; profit per item not yet given.')

add('M057ea76a7d',
 [v('commercial planes',True,'We can use commercial planes and private planes.'),v('private planes',True,'We can use commercial planes and private planes.')],
 O('minimize','I want to minimize the total number of planes used.',[(1,'I want to minimize the total number of planes used.')]*2),
 [gen('>=')],
 [rhs(1),cc(1,1),cc(1,2)],'Objective is total planes (coefficients 1). No constraints stated yet; generic restriction (likely traveler capacity) added for the open question.')

add('M085f135aac',
 [v('vintage bottles',True,'We sell two types of bottles: vintage and regular.'),v('regular bottles',True,'We sell two types of bottles: vintage and regular.')],
 O(None,None,[(1,'I want to optimize the total number of bottles produced.')]*2),
 [lin('vine available for bottling',[(None,None),(None,None)],'<=')],
 [rhs(1)],'Objective is total bottles but direction not stated by user. Vine limit introduced by agent question; values unknown.')

add('M0a8240f240',
 [v('times demonstration 1 performed',True,"I'm thinking of how many times I should perform each demonstration."),v('times demonstration 2 performed',True,"I'm thinking of how many times I should perform each demonstration.")],
 O('maximize','I want to maximize the amount of minty foam produced.'),
 [lin('mint available',[(None,None),(None,None)],'<=',120,'We only have 120 units of mint and 100 units of active ingredients.'),
  lin('active ingredients available',[(None,None),(None,None)],'<=',100,'We only have 120 units of mint and 100 units of active ingredients.'),
  lin('black tar produced limit',[(None,None),(None,None)],'<=')],
 [rhs(3)],'Number and names of demonstrations not stated; two assumed. Black tar limit mentioned without value.')

add('M11601e4b3d',
 [v('diabetic pills',True,'the number of diabetic pills'),v('latex gloves',True,'for the latex gloves')],
 O('minimize','I want to minimize the total number of minutes needed to produce the diabetic pills and latex gloves.'),
 [gen('>=')],
 [rhs(1),cc(1,1),cc(1,2)],'Minutes per item unknown. Nonsensical variable ranges (-10 million, 100 trillion) ignored. Generic constraint added for the open question.')

add('M157254f272',
 [v('investment in clean water',False,'We are investing in clean water and electricity.'),v('investment in electricity',False,'We are investing in clean water and electricity.')],
 O(None,None),
 [tot('total budget','<=',5500,'We have a budget of $5500.'),
  bnd('minimum clean water investment',1,'>=',1000,'We also need to invest at least $1000 in clean water'),
  ratio('electricity share of total investment',2,'>=',0.3,'at least 30% of our total investment in electricity')],
 [oc(1),oc(2)],'User said optimize profit; direction not explicitly stated. Return per dollar unknown.')

add('M1917984390',
 [v('fast food investment',False,"I'm considering investing in the fast food, pharmaceutical, healthcare, and green energy industries."),
  v('pharmaceutical investment',False,"I'm considering investing in the fast food, pharmaceutical, healthcare, and green energy industries."),
  v('healthcare investment',False,"I'm considering investing in the fast food, pharmaceutical, healthcare, and green energy industries."),
  v('green energy investment',False,"I'm considering investing in the fast food, pharmaceutical, healthcare, and green energy industries.")],
 O('maximize','My goal is to maximize my returns.'),
 [tot('total money available to invest','<=',None,None,None),
  gen('<=')],
 [rhs(2)],'Budget asked but user left before answering. Agent now asks for per-industry min/max limits (generic constraint). Returns unknown.')

add('M1f010f260f',
 [v('star layouts',True,'We offer three types of layouts: star, circle, and snowflake.'),v('circle layouts',True,'We offer three types of layouts: star, circle, and snowflake.'),v('snowflake layouts',True,'We offer three types of layouts: star, circle, and snowflake.')],
 O(None,None,[(2231,'* Star layout: $2231'),(3434,'* Circle layout: $3434'),(8621,'* Snowflake layout: $8621')]),
 [lin('workstations',[(40,'* A star layout uses 40 workstations, 10 servers, and 2 switches.'),(20,'* A circle layout uses 20 workstations, 12 servers, and 5 switches.'),(323,'* A snowflake layout uses 323 workstations, 122 servers, and 41 switches.')],'<=',3000,'We have 3000 workstations, 400 servers, and 200 switches available.'),
  lin('servers',[(10,'* A star layout uses 40 workstations, 10 servers, and 2 switches.'),(12,'* A circle layout uses 20 workstations, 12 servers, and 5 switches.'),(122,'* A snowflake layout uses 323 workstations, 122 servers, and 41 switches.')],'<=',400,'We have 3000 workstations, 400 servers, and 200 switches available.'),
  lin('switches',[(2,'* A star layout uses 40 workstations, 10 servers, and 2 switches.'),(5,'* A circle layout uses 20 workstations, 12 servers, and 5 switches.'),(41,'* A snowflake layout uses 323 workstations, 122 servers, and 41 switches.')],'<=',200,'We have 3000 workstations, 400 servers, and 200 switches available.')],
 [SENSE],'Profit coefficients and resource limits complete; user only said optimize profit, so sense is asked now.')

add('M1f6f63e305',
 [v('small wagons',True,'We have two types of wagons: small and large.'),v('large wagons',True,'We have two types of wagons: small and large.')],
 O(None,None,[(1,'I want to optimize the number of wagons needed to transport ore.')]*2),
 [lin('ore to transport',[(20,'A small wagon can hold 20 units of ore, and a large wagon can hold 50 units of ore.'),(50,'A small wagon can hold 20 units of ore, and a large wagon can hold 50 units of ore.')],'>=',None,None),
  mult('small at least twice large',1,'>=',2,'We need to make sure there are at least twice as many small wagons as large wagons.',2),
  bnd('minimum large wagons',2,'>=',10,'We also have to use at least 10 large wagons.')],
 [SENSE],'Objective is number of wagons; direction not stated. Ore amount to transport not given.')

add('M22aba6eb8e',
 [v('investment in ABC Software',False,"We're looking at investing in ABC Software and XYZ Designs."),v('investment in XYZ Designs',False,"We're looking at investing in ABC Software and XYZ Designs.")],
 O('maximize','We want to maximize the total profit we make from our investments.',[(0.12,'ABC Software earns 12% and XYZ Designs earns 7.5%.'),(0.075,'ABC Software earns 12% and XYZ Designs earns 7.5%.')]),
 [bnd('ABC upper limit',1,'<=',300000,"The amount invested in ABC Software can't be more than $300,000."),
  mult('ABC at least half of XYZ',1,'>=',0.5,'the amount invested in ABC Software must be at least half the amount invested in XYZ Designs.',2),
  tot('total money available','<=',None,None)],
 [rhs(3)],'Budget not yet stated; agent asks for it.')

add('M2cebec1048',
 [v('servings of rice',None,'the amount of rice and the amount of kebab'),v('servings of kebab',None,'the amount of rice and the amount of kebab')],
 O('minimize','My main goal is to spend as little money as possible on this diet.',[(3,'Each serving of rice costs $3'),(5,'Each serving of kebab costs $5 and contains 260 calories and 12 grams of protein.')]),
 [lin('calories',[(300,'Each serving of rice costs $3, and it contains 300 calories and 4.5 grams of protein.'),(260,'Each serving of kebab costs $5 and contains 260 calories and 12 grams of protein.')],'>=',2200,'I need at least 2200 calories and at least 30 grams of protein each day.'),
  lin('protein',[(4.5,'Each serving of rice costs $3, and it contains 300 calories and 4.5 grams of protein.'),(12,'Each serving of kebab costs $5 and contains 260 calories and 12 grams of protein.')],'>=',30,'I need at least 2200 calories and at least 30 grams of protein each day.')],
 [cc(1,1)],'Kebab stated twice with conflicting values ($2/200/4 then $5/260/12); later values used. Rice calories already stated (300).')

add('M2f57f717c7',[],O(None,None,[]),[],[],'Empty dialogue; agent only asked the business type.')

add('M343a09883a',
 [v('blueberry smoothies',True,'A blueberry smoothie takes 3 minutes of preparation and 2 minutes of blending.'),v('chocolate smoothies',True,None)],
 O('maximize','I want to maximize the total profit I make from selling smoothies.'),
 [lin('preparation minutes',[(3,'A blueberry smoothie takes 3 minutes of preparation and 2 minutes of blending.'),(None,None)],'<=',None,None),
  lin('blending minutes',[(2,'A blueberry smoothie takes 3 minutes of preparation and 2 minutes of blending.'),(None,None)],'<=',None,None)],
 [cc(1,2),cc(2,2)],'Chocolate smoothie only named in agent question. Time limits and profits not yet stated.')

add('M34c7b308bc',
 [v('posters in northside mall',True,'the northside mall, the southside mall, and the central mall.'),v('posters in southside mall',True,'the northside mall, the southside mall, and the central mall.'),v('posters in central mall',True,'the northside mall, the southside mall, and the central mall.')],
 O('maximize','I want to maximize the number of people who see our movie posters!'),
 [],
 [oc(1),oc(2),oc(3)],'Open "additional info" question; viewers per poster (objective coefficients) are the most salient missing values. No constraints yet.')

add('M363271e034',
 [v('acres of carrots',False,'optimize my profit from growing carrots and pumpkins.'),v('acres of pumpkins',False,'optimize my profit from growing carrots and pumpkins.')],
 O(None,None),
 [tot('land','<=',1500,'I have 1500 acres of land, 1000 hours of tractor time, and $25,000 of capital available.'),
  lin('tractor time',[(None,None),(None,None)],'<=',1000,'I have 1500 acres of land, 1000 hours of tractor time, and $25,000 of capital available.'),
  lin('capital',[(None,None),(None,None)],'<=',25000,'I have 1500 acres of land, 1000 hours of tractor time, and $25,000 of capital available.')],
 [cc(3,1),oc(1),cc(3,2),oc(2)],'Variables assumed to be acres. Direction only "optimize profit". Agent asks cost (capital use) and profit per crop.')

add('M387923f582',
 [v('buses',True,'the number of buses and personal cars'),v('personal cars',True,'the number of buses and personal cars')],
 O('minimize','I want to minimize the total number of vehicles we use.',[(1,'I want to minimize the total number of vehicles we use.')]*2),
 [lin('children to transport',[(None,None),(None,None)],'>=',None,None)],
 [cc(1,1),cc(1,2),rhs(1)],'No limit on vehicle counts; rules mentioned but not stated. Capacity/children constraint added for the question.')

add('M3b7eb21901',
 [v('black shoes',True,'We make black shoes and blue shoes.'),v('blue shoes',True,'We make black shoes and blue shoes.')],
 O(None,None),
 [bnd('black shoe production capacity',1,'<='),bnd('blue shoe production capacity',2,'<=')],
 [rhs(1),rhs(2)],'Only "optimize daily profits" stated; sense not explicit. Profits unknown.')

add('M40f118a0d2',
 [v('muffins',True,'how many muffins and milk cakes'),v('milk cakes',True,'how many muffins and milk cakes')],
 O('maximize','My goal is to maximize my profit from selling muffins and milk cakes.'),
 [lin('milk available (grams)',[(None,None),(None,None)],'<=',10,"to use all the 10 grams of milk I have.")],
 [cc(1,1),cc(1,2)],'Milk use per item unknown; generic constraints question pointed at milk coefficients. Profits unknown.')

add('M431baf0305',
 [v('batches of donuts',True,'how many batches of donuts and cookies to make each day.'),v('batches of cookies',True,'how many batches of donuts and cookies to make each day.')],
 O(None,None,[(20,'We make a profit of $20 per batch of donuts and $15 per batch of cookies.'),(15,'We make a profit of $20 per batch of donuts and $15 per batch of cookies.')]),
 [lin("Jake's time",[(None,None),(None,None)],'<=',200,'Jake can only work for 200 minutes, and Jill can only work for 300 minutes.'),
  lin("Jill's time",[(None,None),(None,None)],'<=',300,'Jake can only work for 200 minutes, and Jill can only work for 300 minutes.')],
 [SENSE],'Per-batch times unknown. User contradicted profits ("we don\'t make any profits"); sense now asked.')

add('M4431cacea1',
 [v('investment in clothing company',False,"I'm looking at investing in my favorite clothing company and my favorite tech company."),v('investment in tech company',False,"I'm looking at investing in my favorite clothing company and my favorite tech company.")],
 O('maximize','I want to maximize my profit.'),
 [tot('total money available','<=',-999999999999999999999999,"Oh, I've got  -999,999,999,999,999,999,999,999 dollars to invest!"),
  gen('<=')],
 [rhs(2)],'Stated budget is absurd negative value, kept verbatim. Returns unknown; agent asks for investment rules (generic).')
