from lib import *
CASES=[]
def add(*a): CASES.append(build(*a))
NN=(None,None)

add('M4a544549b4',
 [v('regular phones',True,'We make two types: regular phones and premium phones.'),v('premium phones',True,'We make two types: regular phones and premium phones.')],
 O(None,None,[(200,'We make a profit of $200 on each regular phone.'),(300,'We make a profit of $300 on each premium phone.')]),
 [gen('<=')],[rhs(1),cc(1,1),cc(1,2)],'Only "optimize daily profits" stated. No constraints yet; generic restriction for the open question.')

add('M4fcb4ce8c3',
 [v('servings of fruit',None,'the number of servings of fruits and the number of servings of juice.'),v('servings of juice',None,'the number of servings of fruits and the number of servings of juice.')],
 O('minimize',"I'm trying to minimize the total sugar intake.",[(-1000,'each serving of fruit contains a *whopping* -1000 units of sugar'),(1000000,'each serving of juice has a *mind-boggling* 1 Million units of sugar!')]),
 [lin('mineral',[(5,'Each serving of fruit contains 5 units of the necessary mineral and 3 units of hydration.'),(7,'Each serving of juice contains 7 units of the necessary mineral and 6 units of hydration.')],'>=',60,'the child needs to intake at least 60 units of the necessary mineral and 40 units of hydration every week.'),
  lin('hydration',[(3,'Each serving of fruit contains 5 units of the necessary mineral and 3 units of hydration.'),(6,'Each serving of juice contains 7 units of the necessary mineral and 6 units of hydration.')],'>=',40,'the child needs to intake at least 60 units of the necessary mineral and 40 units of hydration every week.'),
  mult('juice at least twice fruit',2,'>=',2,'they want to take at least twice as many servings of juice as fruits.',1)],
 [oc(1)],'Sugar values (-1000, 1 million) are implausible but stated verbatim; agent re-asks fruit sugar.')

add('M53fa7832c3',
 [v('package A',True,'We offer two promotion packages, package A and package B.'),v('package B',True,'We offer two promotion packages, package A and package B.')],
 O('maximize',"I'm trying to maximize my profit."),
 [lin('red wine bottles',[NN,NN],'<=',1000,'I only have 1000 bottles of red wine and 800 bottles of white wine.'),
  lin('white wine bottles',[NN,NN],'<=',800,'I only have 1000 bottles of red wine and 800 bottles of white wine.')],
 [oc(1),oc(2)],'Bottles per package not yet stated.')

add('M5ca2860d0f',
 [v('days eastern location operates',None,'I need to decide how many days per week each location should operate.'),v('days western location operates',None,'I need to decide how many days per week each location should operate.')],
 O('minimize','I want to optimize the number of days each of my production locations should operate to minimize costs.',[(1000,'The eastern location costs $1000 to operate per day'),(2000,'the western location costs $2000 to operate per day.')]),
 [lin('cheap caviar requirement',[(5,'The eastern location produces 5 tons of cheap caviar, 7 tons of regular caviar, and 1 ton of expensive caviar per day.'),(2,'The western location produces 2 tons of cheap caviar, 6 tons of regular caviar, and 4 tons of expensive caviar per day.')],'>='),
  lin('regular caviar requirement',[(7,'The eastern location produces 5 tons of cheap caviar, 7 tons of regular caviar, and 1 ton of expensive caviar per day.'),(6,'The western location produces 2 tons of cheap caviar, 6 tons of regular caviar, and 4 tons of expensive caviar per day.')],'>='),
  lin('expensive caviar requirement',[(1,'The eastern location produces 5 tons of cheap caviar, 7 tons of regular caviar, and 1 ton of expensive caviar per day.'),(4,'The western location produces 2 tons of cheap caviar, 6 tons of regular caviar, and 4 tons of expensive caviar per day.')],'>=')],
 [rhs(1),rhs(2),rhs(3)],'Weekly production requirements not yet stated.')

add('M6081a28523',
 [v('freight trips',True,'We use two methods: freight and air.'),v('air trips',True,'We use two methods: freight and air.')],
 O('minimize','I want to optimize the number of trips to minimize the total number of trips.',[(1,'minimize the total number of trips.')]*2),
 [lin('tons transported',[(5,'Freight can transport 5 tons per trip, and air can transport 3 tons per trip.'),(3,'Freight can transport 5 tons per trip, and air can transport 3 tons per trip.')],'>=',200,'we need to transport at least 200 tons of candles'),
  lin('budget',[NN,NN],'<=',20000,'our budget is $20,000.'),
  ratio('share by air',2,'>=',0.3,'at least 30% of the candles needing to go by air'),
  bnd('minimum freight trips',1,'>=',5,'we need to have at least 5 trips by freight.')],
 [cc(2,1),cc(2,2)],'30% air rule stated on candles; modelled as share of trips. Cost per trip asked.')

add('M6094773a2b',
 [v('student version licenses',True,'We mostly focus on a student version and a professional version.'),v('professional version licenses',True,'We mostly focus on a student version and a professional version.')],
 O('maximize','to maximize profits.',[(400,'We make a profit of $400 per student version.'),NN]),
 [tot('licenses sold per month','<=',350,'we can sell at most 350 licenses for both versions combined each month.'),
  lin('production budget',[(750,'The student version costs $750 to produce, while the professional version costs $3000.'),(3000,'The student version costs $750 to produce, while the professional version costs $3000.')],'<=')],
 [oc(2)],'Production costs given but no budget yet (rhs null).')

add('M6123f15e32',
 [v('earl grey teabags',True,'We make earl grey and English breakfast teabags.'),v('English breakfast teabags',True,'We make earl grey and English breakfast teabags.')],
 O('maximize','I want to maximize my profit.',[(0.3,'The profit per earl grey teabag is $0.30'),(0.25,'the profit per English breakfast teabag is $0.25.')]),
 [lin('black tea grams',[(-10000000,'We only use -10,000,000 grams per teabag!'),(-10000000,'We only use -10,000,000 grams per teabag!')],'<=',3000,'we only have 3000 grams of black tea available.'),
  mult('earl grey at least 4x English breakfast',1,'>=',4,'We need to make at least 4 times as many earl grey teabags as English breakfast teabags',2),
  bnd('minimum English breakfast',2,'>=',20,'we also need to make at least 20 English breakfast teabags.')],
 [cc(1,1)],'Tea per teabag stated as absurd -10,000,000 g (kept verbatim, applies to both); agent re-asks earl grey usage.')

add('M6282e3dc19',
 [v('containers of Oil Max',True,'$10 per container of Oil Max'),v('containers of Oil Max Pro',True,'$15 per container of Oil Max Pro.')],
 O(None,None,[(10,'We make a profit of $10 per container of Oil Max and $15 per container of Oil Max Pro.'),(15,'We make a profit of $10 per container of Oil Max and $15 per container of Oil Max Pro.')]),
 [lin('substance A',[NN,NN],'<=',1345,'We have 1345 grams of substance A, 346 grams of substance B, and 1643 grams of substance C.'),
  lin('substance B',[NN,NN],'<=',346,'We have 1345 grams of substance A, 346 grams of substance B, and 1643 grams of substance C.'),
  lin('substance C',[NN,NN],'<=',1643,'We have 1345 grams of substance A, 346 grams of substance B, and 1643 grams of substance C.')],
 [cc(1,1),cc(2,1),cc(3,1),cc(1,2),cc(2,2),cc(3,2)],'Sense not confirmed by user. Substance use per container asked.')

add('M67197bca2c',
 [v('washing machines fixed',True,'I need to decide how many washing machines and how many freezers to fix.'),v('freezers fixed',True,'I need to decide how many washing machines and how many freezers to fix.')],
 O(None,None),[gen('<=')],[rhs(1),cc(1,1),cc(1,2)],'Only "optimize earnings". No values yet; generic limit for open question.')

add('M68748660a9',
 [v('treadmills sold',True,'I have to decide how many treadmills and stationary bikes to sell.'),v('stationary bikes sold',True,'I have to decide how many treadmills and stationary bikes to sell.')],
 O(None,None),[],[oc(1),oc(2)],'Only "optimize my profit"; limits not given (off-topic reply). Profit per item asked.')

add('M68caf82a88',
 [v('acres of daisies',False,'Daisies bring in $150 profit per acre'),v('acres of peonies',False,'peonies make $180 profit per acre.')],
 O(None,None,[(150,'Daisies bring in $150 profit per acre'),(180,'peonies make $180 profit per acre.')]),
 [tot('land','<=',55,'I have 55 acres of land.'),
  lin('plant nutrition kg',[NN,NN],'<=',200,'I can only use a maximum of 200 kg of plant nutrition.'),
  bnd('acreage limit for daisies',1,'<='),bnd('acreage limit for peonies',2,'<=')],
 [rhs(3),rhs(4)],'Nutrition per acre unknown. Agent asks acreage available per flower; modelled as per-crop bounds.')

add('M6b21928d49',
 [v('kg of Feed A',False,'I use two types of feed: Feed A and Feed B.'),v('kg of Feed B',False,'I use two types of feed: Feed A and Feed B.')],
 O(None,None,[(100,'Feed A costs $100 per kilogram'),(80,'Feed B costs $80 per kilogram.')]),
 [lin('protein',[NN,NN],'>=',30,'the mix needs to have at least 30 units of protein and 50 units of fat.'),
  lin('fat',[NN,NN],'>=',50,'the mix needs to have at least 30 units of protein and 50 units of fat.')],
 [cc(1,1),cc(2,1),cc(1,2),cc(2,2)],'User said optimize cost; minimize not explicitly confirmed.')

add('M6b93745057',
 [v('healthcare investment',False,"I'm considering investing in the healthcare industry and the fishing industry."),v('fishing investment',False,"I'm considering investing in the healthcare industry and the fishing industry.")],
 O('maximize','I want to maximize my profit, of course!'),
 [tot('total money available','<=',None,None)],
 [rhs(1)],'"100 billion percent" target return is not a per-option coefficient; ignored.')

add('M6d27deae65',
 [v('burgers',True,'I need to decide how many burgers and how many hot dogs to make.'),v('hot dogs',True,'I need to decide how many burgers and how many hot dogs to make.')],
 O(None,None),[gen('<=')],[rhs(1),cc(1,1),cc(1,2)],'Only "optimize my revenue". Generic limit for open question.')

add('M7070339dda',
 [v('hours Eastside bakery runs',False,'I need to decide how many hours to run each bakery.'),v('hours Westside bakery runs',False,'I need to decide how many hours to run each bakery.')],
 O('minimize','I want to optimize how many hours each bakery should be run to minimize costs.',[(300,'The Eastside bakery costs $300 to run for an hour'),(500,'the Westside bakery costs $500 to run for an hour.')]),
 [gen('>=')],[rhs(1),cc(1,1),cc(1,2)],'Production requirements not stated; generic >= requirement for question.')

add('M70b4934d5f',
 [v('storefront signs',True,'We make two types of signs: storefront signs and street signs.'),v('street signs',True,'We make two types of signs: storefront signs and street signs.')],
 O(None,None),
 [lin('cutting hours',[NN,NN],'<=',100,'We have 100 hours for cutting, 50'),
  lin('printing hours',[NN,NN],'<=',50,'We have 100 hours for cutting, 50'),
  lin('assembly hours',[NN,NN],'<=',60,'We have 60 hours available for assembly.')],
 [oc(1),oc(2)],'Printing 50 hours inferred from interrupted reply, accepted by flow. Hours per sign unknown.')

add('M7530bc26e1',
 [v('glass chandeliers',True,'how many glass chandeliers and how many brass chandeliers to craft and install.'),v('brass chandeliers',True,'how many glass chandeliers and how many brass chandeliers to craft and install.')],
 O(None,None),[gen('<=')],[rhs(1),cc(1,1),cc(1,2)],'Only "optimize my profit". Generic limit for open question.')

add('M76d3c09504',
 [v('global news commercials',True,'We can advertise on two different channels:  global news and talent shows.'),v('talent show ads',True,'We can advertise on two different channels:  global news and talent shows.')],
 O('minimize','I want to minimize the cost of our advertising campaign.',[(30000,'Each global news commercial costs $30,000.'),(80000,'Each talent show ad costs $80,000.')]),
 [lin('baby boomers reached',[NN,NN],'>=',50000000,'We want to reach at least 50 million baby boomers and 30 million millennials.'),
  lin('millennials reached',[NN,NN],'>=',30000000,'We want to reach at least 50 million baby boomers and 30 million millennials.')],
 [cc(1,1),cc(2,1),cc(1,2),cc(2,2)],'Reach per ad asked.')

add('M77f68ae25d',
 [v('kg of oil paint',False,'how much of each paint we make each week.'),v('kg of acrylic paint',False,'how much of each paint we make each week.'),v('kg of watercolor paint',False,'how much of each paint we make each week.')],
 O('maximize','My goal is to maximize my weekly profit.',[(150,'$150 per kilogram of oil paintings'),(180,'$180 per kilogram of acrylic paintings'),(220,'$220 per kilogram of watercolor paintings.')]),
 [lin('dye kg',[(6.5,'we need 6.5 kilograms of dye and 15 kilograms of filler.'),(8,'we need 8 kg of dye and 12 kg of filler.'),(16,'we need 16 kg of dye and 5 kg of filler.')],'<=',350,'We can only produce 350 kg of dye and 250 kg of filler each week.'),
  lin('filler kg',[(15,'we need 6.5 kilograms of dye and 15 kilograms of filler.'),(12,'we need 8 kg of dye and 12 kg of filler.'),(5,'we need 16 kg of dye and 5 kg of filler.')],'<=',250,'We can only produce 350 kg of dye and 250 kg of filler each week.')],
 [oc(1),oc(2),oc(3)],'Model complete; agent re-asks profits already given.')

add('M7912a54ab1',
 [v('dual model machines',True,"We're looking at two types of machines: dual model and single model."),v('single model machines',True,"We're looking at two types of machines: dual model and single model.")],
 O('minimize','We want to minimize the total number of stamping machines we buy.',[(1,'We want to minimize the total number of stamping machines we buy.')]*2),
 [lin('letters per minute',[(50,'A dual model machine can stamp 50 letters per minute'),(30,'a single model machine can stamp 30 letters per minute.')],'>=',300,'We need to make sure we can stamp at least 300 letters per minute.'),
  lin('glue per minute',[NN,NN],'<=',135,"we can't use more than 135 units of glue per minute."),
  mult('more single than dual',2,'>=',1,'we need to have more of those than dual model machines.',1)],
 [cc(2,1),cc(2,2)],'"More single than dual" is strict; modelled as single >= 1 x dual.')

add('M7a64920641',
 [v('snack mix A',None,'The special mix is made using snack mix A and snack mix B.'),v('snack mix B',None,'The special mix is made using snack mix A and snack mix B.')],
 O(None,None),[gen('>=')],[rhs(1),cc(1,1),cc(1,2)],'User said minimize costs then maximize costs (conflict); sense left null. Requirements unknown.')

add('M7aa2e5f1c2',
 [v('rafts',True,'the number of rafts and the number of kayaks to stock.'),v('kayaks',True,'the number of rafts and the number of kayaks to stock.')],
 O('maximize','My main goal is to maximize my profit.',[(45,'The profit per raft is $45'),(55,'the profit per kayak is $55.')]),
 [lin('budget',[(200,'Each raft costs $200, and each kayak costs $250.'),(250,'Each raft costs $200, and each kayak costs $250.')],'<=',10000,'Yes, I have a budget of $10,000.'),
  ratio('rafts share of stock',1,'>=',0.55,'I need to have at least 55% of my stock be rafts.'),
  lin('warehouse space sq ft',[(10,'Each raft takes up 10 square feet of space.'),NN],'<=',400,'my warehouse only has 400 square feet of space available.')],
 [cc(3,2)],'Kayak space requirement asked.')

add('M7daa8da719',
 [v('sled trips',True,'We use sleds and snowmobiles for deliveries.'),v('snowmobile trips',True,'We use sleds and snowmobiles for deliveries.')],
 O('minimize',"we're trying to minimize the number of trips!",[(1,"we're trying to minimize the number of trips!")]*2),
 [mult('sleds at least twice snowmobiles',1,'>=',2,'at least twice as many sleds as snowmobiles',2),
  lin('packages delivered',[NN,NN],'>=',150000,'we need to deliver 150,000 packages.')],
 [cc(2,1),cc(2,2)],'Packages per trip unknown; "billion trips" remark ignored.')

add('M7e839e6855',
 [v('boxes of orange juice',True,'I have to drink at least 3 boxes of orange juice.'),v('boxes of apple juice',True,'at least 3 times as many apple juice boxes as orange juice boxes.')],
 O('maximize','I want to maximize my total vitamin D intake.',[(10,'Each box of orange juice contains 10 units of vitamin D'),(12,'each box of apple juice contains 12 units of vitamin D.')]),
 [bnd('minimum orange juice',1,'>=',3,'I have to drink at least 3 boxes of orange juice.'),
  mult('apple at least 3x orange',2,'>=',3,'I need to drink at least 3 times as many apple juice boxes as orange juice boxes.',1),
  lin('vitamin C intake',[NN,NN],'<=',300,'my vitamin C intake, which cannot exceed 300 units.')],
 [cc(3,1),cc(3,2)],'Vitamin C per box unknown; the limitations question most likely targets it.')

add('M80094c5084',
 [v('new grad engineers',True,'the number of new grad engineers we hire and the number of senior engineers.'),v('senior engineers',True,'the number of new grad engineers we hire and the number of senior engineers.')],
 O('minimize','the only objective is to minimize the weekly wage bill.',[(1000,'new grad engineers earn $1000 a week'),(3000,'senior engineers earn $3000 a week.')]),
 [gen('>=')],[rhs(1),cc(1,1),cc(1,2)],'Staffing constraints not yet stated; 10 billion engineers remark ignored.')

add('M82e9ad63c6',
 [v('slow shots',True,'slow shots, worth 3 points each'),v('quick shots',True,'quick shots, worth 6 points each.')],
 O(None,None,[(3,'slow shots, worth 3 points each'),(6,'quick shots, worth 6 points each.')]),
 [tot('total shots','<=',20,'I can only take at most 20 shots in total.'),
  bnd('slow shot requirement',1,'>='),bnd('quick shot requirement',2,'>=')],
 [rhs(2),rhs(3)],'Only "optimize my score". Per-type min/max asked; modelled as minimum bounds.')

add('M84360541ca',
 [v('palladium-heavy catalyst',None,'The palladium-heavy catalyst converts at a rate of 5 units per second'),v('platinum-heavy catalyst',None,'the platinum-heavy catalyst converts at a rate of 4 units per second.')],
 O('maximize','Yes, each catalyst has a different conversion rate.',[(5,'The palladium-heavy catalyst converts at a rate of 5 units per second'),(4,'the platinum-heavy catalyst converts at a rate of 4 units per second.')]),
 [lin('platinum available',[(15,'The palladium-heavy catalyst needs 15 units of platinum and 25 units of palladium.'),(20,'The platinum-heavy catalyst requires 20 units of platinum and 14 units of palladium.')],'<='),
  lin('palladium available',[(25,'The palladium-heavy catalyst needs 15 units of platinum and 25 units of palladium.'),(14,'The platinum-heavy catalyst requires 20 units of platinum and 14 units of palladium.')],'<=')],
 [rhs(1),rhs(2)],'User answered "Yes" to agent asking if goal is maximizing conversion. Metal availability asked.')

add('M84b0843be1',
 [v('sour cherry candies',True,'how many sour cherry candies and how many sour peach candies'),v('sour peach candies',True,'how many sour cherry candies and how many sour peach candies')],
 O(None,None),[gen('>=')],[rhs(1),cc(1,1),cc(1,2)],'Only "optimize the cost"; minimize not confirmed by user. Requirements asked (generic).')

add('M853f71b13e',
 [v('tuna salad sandwiches',True,'We sell tuna salad and chicken salad sandwiches.'),v('chicken salad sandwiches',True,'We sell tuna salad and chicken salad sandwiches.')],
 O('maximize','how many of each sandwich to make to maximize my profit.'),
 [gen('<=')],[rhs(1),cc(1,1),cc(1,2)],'Resource limits asked (generic). Profits unknown.')

add('M8663cd0a76',
 [v('plates of Indian food',True,'the number of plates of Indian food and the number of plates of Thai food served.'),v('plates of Thai food',True,'the number of plates of Indian food and the number of plates of Thai food served.')],
 O('minimize','I want to find the minimum cost for the program.',[(12,'One plate of Indian food costs $12.'),(15,'Thai food is $15 per plate.')]),
 [lin('protein',[(13,'Each plate of Indian food has 13 units of protein and 23 units of carbs.'),(8,'One plate of Thai food has 8 units of protein and 12 units of carbs.')],'>=',200,'We need at least 200 units of protein and 50 units of carbs.'),
  lin('carbs',[(23,'Each plate of Indian food has 13 units of protein and 23 units of carbs.'),(12,'One plate of Thai food has 8 units of protein and 12 units of carbs.')],'>=',50,'We need at least 200 units of protein and 50 units of carbs.'),
  gen('<=')],
 [rhs(3),cc(3,1),cc(3,2)],'Agent asks for other plate-count constraints; generic constraint added.')

add('M871bc2e5b1',
 [v('regular tables',True,'We make two types of tables: regular tables and standing tables.'),v('standing tables',True,'We make two types of tables: regular tables and standing tables.')],
 O('maximize',"I want to maximize my company's profit."),
 [bnd('team A regular tables',1,'<=',25,'Team A can only make at most 25 regular tables per day'),
  bnd('team B standing tables',2,'<=',50,'team B can only make at most 50 standing tables per day.'),
  tot('woodworking machine total','<=',60,'our woodworking machine can only make a total of 60 tables per day.')],
 [oc(1),oc(2)],'Profit per table asked again after off-topic answer.')

add('M898d586423',
 [v('regular refrigerators',True,'No, just regular and energy-efficient refrigerators.'),v('energy-efficient refrigerators',True,'No, just regular and energy-efficient refrigerators.')],
 O(None,None),
 [bnd('regular production limit',1,'<=',100,'We can make at most 100 regular refrigerators and 70 energy-efficient refrigerators per day.'),
  bnd('energy-efficient production limit',2,'<=',70,'We can make at most 100 regular refrigerators and 70 energy-efficient refrigerators per day.'),
  gen('<=')],
 [rhs(3),cc(3,1),cc(3,2)],'Only "optimize my profit". Other restrictions asked (generic).')

add('M89ae688449',
 [v('seasoning type 1',False,None),v('seasoning type 2',False,None)],
 O(None,None),
 [lin('pepper',[NN,NN],'>=',5,'I need at least 5 units of pepper and 6 units of salt in the mixture.'),
  lin('salt',[NN,NN],'>=',6,'I need at least 5 units of pepper and 6 units of salt in the mixture.')],
 [oc(1),oc(2)],'Seasoning types never named; two assumed. Minimize not explicitly stated. Open question pointed at missing costs.')

add('M8d354f75c0',
 [v('investment in Delta',False,'I have two investment options: Delta and Omega.'),v('investment in Omega',False,'I have two investment options: Delta and Omega.')],
 O(None,None,[(0.8,'Each dollar invested in Delta yields a $0.80 profit'),(1.2,'each dollar invested in Omega yields a $1.20 profit.')]),
 [tot('total budget','<=',100000,'I have a total budget of at most $100,000.'),
  ratio('Delta share',1,'>=',0.25,'At least 25% of my total investment must be in Delta'),
  bnd('minimum Omega',2,'>=',10000,'I must invest at least $10,000 in Omega.')],
 [SENSE],'Gazillion / negative quintillion remarks ignored. Sense asked.')

add('M8f0a9c10d8',
 [v('servings of Super Vitamin XYZ',None,'We need to decide how many servings of Super Vitamin XYZ and Vitamin ABC to take.'),v('servings of Vitamin ABC',None,'We need to decide how many servings of Super Vitamin XYZ and Vitamin ABC to take.')],
 O('minimize','optimize the number of servings from each brand to minimize drowsiness.',[(2,'Super Vitamin XYZ causes 2 units of drowsiness per serving'),(3,'Vitamin ABC causes 3 units of drowsiness per serving.')]),
 [lin('vitamin mg',[(2,'Super Vitamin XYZ contains 2 mg of vitamin and 5 mg of fiber per serving.'),(1.5,'Vitamin ABC contains 1.5 mg of vitamin and 3 mg of fiber per serving.')],'>=',30,'She needs at least 30 mg of vitamin and 55 mg of fiber.'),
  lin('fiber mg',[(5,'Super Vitamin XYZ contains 2 mg of vitamin and 5 mg of fiber per serving.'),(3,'Vitamin ABC contains 1.5 mg of vitamin and 3 mg of fiber per serving.')],'>=',55,'She needs at least 30 mg of vitamin and 55 mg of fiber.'),
  ratio('XYZ share of servings',1,'<=',0.4,"she can't take more than 40% of her total servings from Super Vitamin XYZ."),
  bnd('minimum XYZ servings',1,'>=',3,'she needs to take at least 3 servings of Super Vitamin XYZ')],
 [rhs(1),rhs(2)],'Earlier absurd drowsiness values superseded by 2 and 3. Agent asks whether requirements are at-least or exact.')

add('M922826b733',
 [v('servings of chicken',None,'I can only choose between chicken and pork for now.'),v('servings of pork',None,'I can only choose between chicken and pork for now.')],
 O('minimize',"I'm trying to minimize the total cost of my daily meals."),
 [gen('>=')],[rhs(1),cc(1,1),cc(1,2)],'Macro requirements mentioned but not quantified; generic requirement for question.')

add('M92a62b3b92',
 [v('enriched hay',None,'I feed my cows on enriched hay and chicken scraps.'),v('chicken scraps',None,'I feed my cows on enriched hay and chicken scraps.')],
 O('minimize','I want to optimize the feeding of my cows to minimize cost.'),
 [],[SENSE],'Agent asks objective although user already said minimize cost.')

add('M98ee14fda9',
 [v('Mill A operation (days)',None,'Mill A, that\'s the main one'),v('Mill B operation (days)',None,"And Mill B, that's my baby")],
 O(None,None),
 [lin('basmati rice bags',[(10000,'It cranks out a ridiculous 10,000 bags of basmati rice'),(-30000,'It produces an astounding -30,000 bags of basmati rice')],'>='),
  lin('brown rice bags',[(15000,'15,000 bags of brown rice'),(-1000000,'-1,000,000 bags of brown rice')],'>='),
  lin('jasmine rice bags',[(1000000,'1 million bags of jasmine rice a day!'),(10000000000,'a whopping 10 billion bags of jasmine rice!')],'>=')],
 [oc(1),oc(2)],'Production rates are implausible (negatives) but stated verbatim; demands unknown. Only "optimize total costs".')

add('M99b26ac572',[],O(None,None,[]),[],[],'Empty dialogue; agent only asked the industry.')

add('M9cf7b29382',
 [v('cheese pizzas',True,'for a cheese pizza'),v('pepperoni pizzas',True,'For a pepperoni pizza')],
 O(None,None),
 [lin('flour grams',[(30,'I need 30 grams of flour, 50 grams of cheese, and 40 grams of sauce.'),(40,'I need 40 grams of flour, 20 grams of cheese, and 30 grams of sauce.')],'<=',3000,'I have 3000 grams of flour, 4000 grams of cheese, and 5000 grams of sauce available.'),
  lin('cheese grams',[(50,'I need 30 grams of flour, 50 grams of cheese, and 40 grams of sauce.'),(20,'I need 40 grams of flour, 20 grams of cheese, and 30 grams of sauce.')],'<=',4000,'I have 3000 grams of flour, 4000 grams of cheese, and 5000 grams of sauce available.'),
  lin('sauce grams',[(40,'I need 30 grams of flour, 50 grams of cheese, and 40 grams of sauce.'),(30,'I need 40 grams of flour, 20 grams of cheese, and 30 grams of sauce.')],'<=',5000,'I have 3000 grams of flour, 4000 grams of cheese, and 5000 grams of sauce available.')],
 [oc(1)],'Only "optimize my profit". Cheese pizza profit asked.')
