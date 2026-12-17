package interfacedemo;
//接口类的实现类，可以实现多个接口
public class B implements A {
    @Override
    public void method() {
        System.out.println("子类重写了接口方法");
        A.super.method2();//调用接口中默认方法
    }
    //重写默认方法
    @Override
    public void method2() {
        System.out.println("子类重写了默认方法");
    }
}
