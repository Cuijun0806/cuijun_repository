package innerclassdemo;
//匿名内部类：没有名字的内部类
public class Test {
    public static void main(String[] args) {
        //匿名内部类new A(){}
        A a = new A(){
            public void method(){
                System.out.println("🐱某种动物猫在叫");
            }
        };
        B(a);

        A a1 = new A(){
            public void method(){
                System.out.println("🐕某种动物狗在叫");
            }
        };
        B(a1);

        B(new A(){
            public void method(){
                System.out.println("🐖某种动物猪在叫");
            }
        });
    }
    public static void B(A animal){
        System.out.println("-".repeat(10)+"叫声开始"+"-".repeat(10));
        animal.method();
        System.out.println("-".repeat(10)+"叫声结束"+"-".repeat(10));
        System.out.println("*".repeat(30));
    }
}